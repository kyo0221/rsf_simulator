"""scripts/make_tsukuba_aerial.py の純関数のテスト (重い処理・ネット・PCD は使わない)"""
import importlib.util
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SCRIPT = os.path.join(ROOT, 'scripts', 'make_tsukuba_aerial.py')


@pytest.fixture(scope='module')
def mod():
    spec = importlib.util.spec_from_file_location('make_tsukuba_aerial', SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _texture(h=300, w=300, seed=0):
    """細かさ 0.3 m 程度のランダムなテクスチャ + 線 (res=0.1 m/px)"""
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 3.0)
    t = (t - t.mean()) / t.std()
    t[100:103, :] += 4
    t[:, 150:153] += 4
    t[200:204, 50:250] -= 4
    return t.astype(np.float32)


def _shift(img, dx_px, dy_px):
    """内容を右へ dx_px、下へ dy_px 動かす (サブピクセル可、端は反射)"""
    m = np.float32([[1, 0, dx_px], [0, 1, dy_px]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT)


# ---- estimate_offset ----

def test_estimate_offset_recovers_known_shift(mod):
    inten = _texture(400, 400)
    conf = np.ones_like(inten)
    # 写真の内容は強度に対し東へ 0.3 m、北へ -0.2 m (= 南へ 0.2 m) ずれている
    photo = _shift(inten, 3.0, 2.0)    # 右 3 px = 東 0.3 m、下 2 px = 南 0.2 m
    dx, dy = mod.estimate_offset(photo, inten, conf, 0.1)
    # 戻す量: 西へ 0.3 m、北へ 0.2 m
    assert dx == pytest.approx(-0.3, abs=0.05)
    assert dy == pytest.approx(0.2, abs=0.05)


def test_estimate_offset_shift_back_matches(mod):
    inten = _texture(400, 400, seed=1)
    conf = np.ones_like(inten)
    photo = _shift(inten, -2.0, -3.0)    # 西 0.2 m、北 0.3 m
    dx, dy = mod.estimate_offset(photo, inten, conf, 0.1)
    # 戻す: 写真を東へ dx、北へ dy (= 右へ dx/res、上へ dy/res = 下へ -dy/res)
    back = _shift(photo, dx / 0.1, -dy / 0.1)
    err_after = np.abs(back - inten)[30:-30, 30:-30].mean()
    err_before = np.abs(photo - inten)[30:-30, 30:-30].mean()
    assert err_after < 0.3 * err_before


def test_estimate_offset_zero(mod):
    inten = _texture()
    dx, dy = mod.estimate_offset(inten.copy(), inten, np.ones_like(inten), 0.1)
    assert abs(dx) < 0.05 and abs(dy) < 0.05


def test_estimate_offset_ignores_zero_conf(mod):
    inten = _texture(400, 400, seed=2)
    conf = np.ones_like(inten)
    conf[:, 200:] = 0                      # 右半分は点なし
    photo = _shift(inten, 3.0, 2.0)
    # conf=0 の側は強度が無意味 (ゴミ) でも結果に影響しないこと
    inten_bad = inten.copy()
    inten_bad[:, 200:] = np.random.default_rng(5).normal(size=inten[:, 200:].shape) * 3
    dx, dy = mod.estimate_offset(photo, inten_bad, conf, 0.1)
    assert dx == pytest.approx(-0.3, abs=0.05)
    assert dy == pytest.approx(0.2, abs=0.05)


def test_estimate_offset_other_resolution(mod):
    inten = _texture(300, 300, seed=3)
    photo = _shift(inten, 3.0, 2.0)
    dx, dy = mod.estimate_offset(photo, inten, np.ones_like(inten), 0.1, max_shift_m=1.0)
    assert dx == pytest.approx(-0.3, abs=0.05)
    assert dy == pytest.approx(0.2, abs=0.05)


# ---- 保存 ----

def test_save_jpeg_is_444_q90(mod, tmp_path):
    from PIL import Image, JpegImagePlugin
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8), (0, 0), 1.0)
    p = str(tmp_path / 't.jpg')
    mod.save_jpeg(p, img)
    with Image.open(p) as im:
        assert JpegImagePlugin.get_sampling(im) == 0     # 4:4:4
        assert im.size == (64, 64)
        # 品質 90 の輝度量子化テーブル先頭は 3 (q=95 なら 2)
        assert im.quantization[0][0] == 3


def _photo(h=120, w=160, seed=3):
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 4.0)
    base = (base - base.min()) / (base.max() - base.min())
    return (60 + 120 * base).astype(np.uint8)


def test_fuse_hd_zero_conf_is_identity(mod):
    photo = _photo()
    inten = np.random.default_rng(0).random(photo.shape[:2]).astype(np.float32) * 5
    conf = np.zeros(photo.shape[:2], np.float32)
    out = mod.fuse_hd(photo, inten, conf)
    assert out.dtype == np.uint8 and out.shape == photo.shape
    assert np.array_equal(out, photo)


def test_fuse_hd_bright_spot_brightens_and_desaturates(mod):
    photo = np.zeros((200, 200, 3), np.uint8)
    photo[:] = (90, 120, 140)                  # 彩度のある一様な色 (BGR)
    inten = np.full((200, 200), 2.0, np.float32)
    inten[95:105, 95:105] = 4.0                # 明るい塗装
    conf = np.ones((200, 200), np.float32)
    out = mod.fuse_hd(photo, inten, conf)
    lab_in = cv2.cvtColor(photo, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_out = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    assert lab_out[100, 100, 0] > lab_in[100, 100, 0] + 20
    chroma_in = np.hypot(lab_in[100, 100, 1] - 128, lab_in[100, 100, 2] - 128)
    chroma_out = np.hypot(lab_out[100, 100, 1] - 128, lab_out[100, 100, 2] - 128)
    assert chroma_out < 0.6 * chroma_in
    # 一様な所は変わらない (d ~ 0)
    assert abs(lab_out[20, 20, 0] - lab_in[20, 20, 0]) < 3


def test_fuse_hd_dark_line_darkens(mod):
    photo = np.full((200, 200, 3), 150, np.uint8)
    inten = np.full((200, 200), 2.0, np.float32)
    inten[:, 98:102] = 0.5
    out = mod.fuse_hd(photo, inten, np.ones((200, 200), np.float32))
    assert out[100, 100, 0] < photo[100, 100, 0] - 20


def test_fuse_hd_partial_conf_keeps_outside(mod):
    photo = _photo(200, 300)
    inten = np.random.default_rng(1).random(photo.shape[:2]).astype(np.float32) * 5
    conf = np.zeros(photo.shape[:2], np.float32)
    conf[:, :100] = 1
    out = mod.fuse_hd(photo, inten, conf)
    assert np.array_equal(out[:, 150:], photo[:, 150:])    # w = 0 の所 (境界から十分離れた所)
    assert not np.array_equal(out[:, :90], photo[:, :90])


def _write_pcd(path, pts):
    hdr = ('# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n'
           'WIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n' % (len(pts), len(pts)))
    with open(path, 'wb') as f:
        f.write(hdr.encode())
        f.write(np.asarray(pts, np.float32).tobytes())


def test_dense_ground_grids_chunked_matches_single(mod, tmp_path):
    rng = np.random.default_rng(0)
    n = 5000
    pts = np.column_stack([rng.uniform(-129, -120, n), rng.uniform(250, 259, n),
                           rng.uniform(0, 1, n), rng.uniform(0, 50, n)]).astype(np.float32)
    # 範囲外の点
    pts = np.vstack([pts, [[1000, 0, 0, 10], [0, 1000, 0, 10], [-500, 0, 0, 10]]]).astype(np.float32)
    p = str(tmp_path / 'd.pcd')
    _write_pcd(p, pts)
    shape = (int(round((mod.Y_MAX - mod.Y_MIN) / 0.05)), int(round((mod.X_MAX - mod.X_MIN) / 0.05)))
    s1, c1 = mod.dense_ground_grids(p, shape, 0.05, chunk=700)
    s2, c2 = mod.dense_ground_grids(p, shape, 0.05, chunk=10 ** 7)
    assert np.array_equal(c1, c2) and np.allclose(s1, s2)
    assert s1.shape == shape and s1.dtype == np.float32
    assert 0 < c1.sum() < n          # z < zmin + 0.12 の地面点だけ
    assert s1.sum() > 0


def test_dense_ground_grids_ground_filter(mod, tmp_path):
    # 同じ 0.3 m 格子に低い点と 0.5 m 高い点: 高い方は捨てる
    pts = [[-100.0, 100.0, 0.0, 10.0], [-100.0, 100.0, 0.5, 20.0], [-100.02, 100.02, 0.05, 30.0]]
    p = str(tmp_path / 'd.pcd')
    _write_pcd(p, pts)
    shape = (int(round((mod.Y_MAX - mod.Y_MIN) / 0.05)), int(round((mod.X_MAX - mod.X_MIN) / 0.05)))
    s, c = mod.dense_ground_grids(p, shape, 0.05, chunk=2)
    assert c.sum() == 2
    assert s.sum() == pytest.approx(np.log1p(10.0) + np.log1p(30.0), rel=1e-5)


def test_hd_intensity_image_conf_and_range(mod):
    s = np.zeros((100, 100), np.float32)
    c = np.zeros((100, 100), np.float32)
    s[:, :50] = np.log1p(20.0)
    c[:, :50] = 1.0
    inten, conf = mod.hd_intensity_from_grids(s, c)
    assert conf[50, 10] == 1.0 and conf[50, 90] == 0.0
    assert inten[50, 10] == pytest.approx(np.log1p(20.0), abs=0.05)
    assert inten.dtype == np.float32 and conf.dtype == np.float32


def test_denoise_nlm_tiled_close_to_full(mod):
    rng = np.random.default_rng(4)
    base = np.zeros((300, 400), np.uint8)
    base[:, 150:200] = 180
    img = np.clip(base + rng.normal(0, 15, base.shape), 0, 255).astype(np.uint8)
    full = cv2.fastNlMeansDenoising(img, None, 12, 5, 15)
    tiled = mod.denoise_nlm_tiled(img, tile=128, overlap=32)
    assert tiled.shape == img.shape and tiled.dtype == np.uint8
    assert np.abs(tiled.astype(int) - full.astype(int)).mean() < 1.0


def test_denoise_nlm_tiled_skip_mask_keeps_input(mod):
    img = np.random.default_rng(5).integers(0, 255, (200, 200), dtype=np.uint8)
    mask = np.zeros(img.shape, bool)
    out = mod.denoise_nlm_tiled(img, tile=64, overlap=16, mask=mask)   # 対象なし = 何もしない
    assert np.array_equal(out, img)


def test_save_jpeg_quality_arg(mod, tmp_path):
    img = np.random.default_rng(6).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    p90, p80 = str(tmp_path / 'a.jpg'), str(tmp_path / 'b.jpg')
    mod.save_jpeg(p90, img)
    mod.save_jpeg(p80, img, quality=80)
    assert os.path.getsize(p80) < os.path.getsize(p90)


def test_constants_and_output_path(mod):
    assert mod.RES == 0.05
    assert round((mod.X_MAX - mod.X_MIN) / mod.RES) == 13800
    assert round((mod.Y_MAX - mod.Y_MIN) / mod.RES) == 7800
    expect = os.path.join(ROOT, 'models', 'tsukuba', 'materials', 'textures', 'tsukuba_aerial.jpg')
    assert os.path.normpath(mod.tex_path) == os.path.normpath(expect)
    assert not hasattr(mod, 'hd_tex_path') and not hasattr(mod, 'HD_RES')


def test_only_hd_pipeline_remains(mod):
    for name in ('add_intensity_detail', 'intensity_image', 'ground_intensity', 'make_texture_hd'):
        assert not hasattr(mod, name)
    assert callable(mod.make_texture)


def test_main_has_no_hd_flag_and_routes(mod, monkeypatch, tmp_path):
    called = {}
    monkeypatch.setattr(mod, 'make_texture', lambda dense: called.setdefault('dense', dense))
    monkeypatch.setattr(sys, 'argv', ['x'])
    mod.main()
    assert called['dense'] == mod.dense_pcd_path
    called.clear()
    monkeypatch.setattr(sys, 'argv', ['x', '/some/dense.pcd'])
    mod.main()
    assert called['dense'] == '/some/dense.pcd'
    monkeypatch.setattr(sys, 'argv', ['x', '--hd'])
    with pytest.raises(SystemExit):
        mod.main()


def test_main_obj_routes(mod, monkeypatch):
    got = []
    monkeypatch.setattr(mod, 'make_textured_obj', lambda a, b: got.append((a, b)))
    monkeypatch.setattr(sys, 'argv', ['x', '--obj', 'in.obj', 'out.obj'])
    mod.main()
    assert got == [('in.obj', 'out.obj')]


def test_make_textured_obj_uv(mod, tmp_path):
    src, dst = str(tmp_path / 'a.obj'), str(tmp_path / 'b.obj')
    with open(src, 'w') as f:
        f.write('v -130 -130 0\nv 560 260 1\nv 215 65 0\nvn 0 0 1\nf 1//1 2//1 3//1\n')
    mod.make_textured_obj(src, dst)
    text = open(dst).read()
    assert 'vt 0.000000 0.000000' in text and 'vt 1.000000 1.000000' in text and 'vt 0.500000 0.500000' in text
    assert 'f 1/1/1 2/2/1 3/3/1' in text


# ---- 構成 (高精度版が唯一の既定) ----

def test_model_uses_hd_texture_directly():
    sdf = open(os.path.join(ROOT, 'models', 'tsukuba', 'model.sdf'), encoding='utf-8').read()
    assert 'model://tsukuba/materials/textures/tsukuba_aerial.jpg' in sdf
    assert 'tsukuba_hd' not in sdf and '_hd' not in sdf
    path = os.path.join(ROOT, 'models', 'tsukuba', 'materials', 'textures', 'tsukuba_aerial.jpg')
    img = cv2.imread(path)
    assert img is not None and img.shape[:2] == (7800, 13800)


def test_no_standard_or_aerial_switch_left():
    assert not os.path.exists(os.path.join(ROOT, 'models', 'tsukuba_hd'))
    assert not os.path.exists(os.path.join(ROOT, 'launch', 'aerial_world.py'))
    assert not os.path.exists(os.path.join(ROOT, 'tests', 'test_aerial_world.py'))
    launch = open(os.path.join(ROOT, 'launch', 'rsf_simulator.launch.py'), encoding='utf-8').read()
    for word in ('aerial', 'tsukuba_hd', 'OpaqueFunction(function=make_gazebo)', 'tempfile'):
        assert word not in launch
    world = open(os.path.join(ROOT, 'worlds', 'tsukuba.sdf'), encoding='utf-8').read()
    assert 'model://tsukuba</uri>' in world


def test_notice_describes_texture():
    notice = open(os.path.join(ROOT, 'models', 'tsukuba', 'NOTICE'), encoding='utf-8').read()
    assert '国土地理院' in notice and '反射強度' in notice and 'make_tsukuba_aerial.py' in notice
    assert 'tc-datasets/tree/add-map' in notice
