# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files
from PyInstaller.utils.hooks import collect_submodules
from PyInstaller.utils.hooks import collect_all
from PyInstaller.utils.hooks import copy_metadata

datas = [('limacoid_app.py', '.'), ('update.ps1', '.'), ('CHANGELOG.md', '.')]
binaries = []
hiddenimports = ['scipy.spatial.transform._rotation_groups', 'scipy._lib.messagestream', 'streamlit.runtime.scriptrunner.magic_funcs', 'altair', 'pyarrow', 'uvicorn', 'starlette', 'anyio', 'websockets']
datas += collect_data_files('trimesh')
datas += collect_data_files('fontTools')
datas += copy_metadata('streamlit')
datas += copy_metadata('build123d')
datas += copy_metadata('nanocct')
datas += copy_metadata('trimesh')
datas += copy_metadata('lib3mf')
hiddenimports += collect_submodules('trimesh')
tmp_ret = collect_all('streamlit')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('nanocct')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('build123d')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('lib3mf')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['launcher.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='LamacoidGenerator',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
