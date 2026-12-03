"""Compatibility entry point for example/fixtures/generate_export_test_assets.py."""
if __package__:
    from .fixtures.generate_export_test_assets import generate, main
else:
    from fixtures.generate_export_test_assets import generate, main

if __name__ == "__main__":
    main()
