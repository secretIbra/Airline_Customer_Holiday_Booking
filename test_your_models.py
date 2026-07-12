"""
Quick Test: Your 3 OpenRouter Models
Tests GPT-5 Nano, GPT-4.1 Nano, and Gemini 2.0 Flash Lite
"""

import os
import requests

def test_model(model_id, model_name):
    """Test a single model"""
    print(f"\nTesting: {model_name}")
    print(f"Model ID: {model_id}")
    print("-" * 50)
    
    api_key = os.environ.get("OPENROUTER_API_KEY")
    
    if not api_key:
        print("❌ API key not set!")
        return False
    
    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": model_id,
                "messages": [
                    {"role": "user", "content": "Say 'Hello from " + model_name + "!'"}
                ],
                "max_tokens": 50
            },
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            answer = data['choices'][0]['message']['content']
            print(f"✅ Response: {answer}")
            return True
        else:
            print(f"❌ Failed: {response.status_code}")
            print(f"   Error: {response.text[:100]}")
            return False
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def main():
    print("\n" + "="*70)
    print("TESTING YOUR 3 OPENROUTER MODELS")
    print("="*70)
    
    # Check API key
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("\n❌ OPENROUTER_API_KEY not set!")
        print("\nSet it with:")
        print("  $env:OPENROUTER_API_KEY = 'sk-or-v1-YOUR_KEY'")
        print("\nGet your key at: https://openrouter.ai/keys")
        return
    
    print(f"\n✅ API key found: {api_key[:20]}...")
    
    # Test each model
    models = [
        ('openai/gpt-5-nano', 'GPT-5 Nano'),
        ('openai/gpt-4.1-nano', 'GPT-4.1 Nano'),
        ('google/gemini-2.0-flash-lite-001', 'Gemini 2.0 Flash Lite')
    ]
    
    results = []
    for model_id, model_name in models:
        success = test_model(model_id, model_name)
        results.append((model_name, success))
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    for model_name, success in results:
        status = "✅ WORKING" if success else "❌ FAILED"
        print(f"{model_name:<25} {status}")
    
    passed = sum(1 for _, s in results if s)
    print(f"\n{passed}/3 models working")
    
    if passed == 3:
        print("\n🎉 All models working! You're ready to go!")
    elif passed > 0:
        print(f"\n⚠️  {3-passed} model(s) failed. Check the errors above.")
    else:
        print("\n❌ All models failed. Check your API key and internet connection.")
    
    print("="*70)

if __name__ == "__main__":
    main()
