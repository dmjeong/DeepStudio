"""Compatibility entry point for example/fixtures/generate_test_assets.py."""
if __package__:
    from .fixtures.generate_test_assets import main
else:
    from fixtures.generate_test_assets import main

if __name__ == "__main__":
    main()
