def test_import_src():
    import importlib
    module = importlib.import_module('src')
    # ensure main is exposed
    assert hasattr(module, 'main')
