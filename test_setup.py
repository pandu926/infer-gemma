#!/usr/bin/env python3
"""
Quick test to verify Gemma setup
"""

import sys
import os

def test_imports():
    """Test if required packages are installed"""
    print("Testing imports...")
    try:
        import llama_cpp
        print("✓ llama-cpp-python installed")
    except ImportError:
        print("✗ llama-cpp-python not found")
        return False

    try:
        import flask
        print("✓ Flask installed")
    except ImportError:
        print("✗ Flask not found")
        return False

    return True

def test_model_file():
    """Test if model file exists"""
    print("\nTesting model file...")
    model_path = "models/gemma/gemma-3-1b-it-Q4_K_M.gguf"

    if os.path.exists(model_path):
        size_mb = os.path.getsize(model_path) / (1024 * 1024)
        print(f"✓ Model file found: {size_mb:.1f} MB")
        return True
    else:
        print(f"✗ Model file not found at {model_path}")
        return False

def test_model_load():
    """Test if model can be loaded"""
    print("\nTesting model loading...")
    try:
        from inference import GemmaInference
        print("Initializing model (this may take a moment)...")
        gemma = GemmaInference()
        print("✓ Model loaded successfully")
        return True
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        return False

def test_inference():
    """Test basic inference"""
    print("\nTesting inference...")
    try:
        from inference import GemmaInference
        gemma = GemmaInference()
        response = gemma.generate("Say hello", max_tokens=50)
        print(f"✓ Inference successful")
        print(f"  Response: {response[:100]}...")
        return True
    except Exception as e:
        print(f"✗ Inference failed: {e}")
        return False

def main():
    print("=" * 60)
    print("Gemma 3 1B Setup Test")
    print("=" * 60)
    print()

    tests = [
        ("Package imports", test_imports),
        ("Model file", test_model_file),
        ("Model loading", test_model_load),
        ("Inference", test_inference)
    ]

    results = []
    for name, test_func in tests:
        print(f"\n{'=' * 60}")
        print(f"Test: {name}")
        print(f"{'=' * 60}")
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"✗ Test crashed: {e}")
            results.append((name, False))

    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")

    total = len(results)
    passed = sum(1 for _, r in results if r)

    print(f"\n{passed}/{total} tests passed")

    if passed == total:
        print("\n✓ Setup is ready! You can start using Gemma.")
        print("\nRun web interface:")
        print("  ./run_web.sh")
        print("\nOr CLI:")
        print("  ./run_cli.sh")
        return 0
    else:
        print("\n✗ Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
