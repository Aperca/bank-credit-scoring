import requests
import time

def test_api_local():
    print("🧪 Testing API endpoints...")
    
    base_url = "http://localhost:8000"
    
    endpoints = [
        ("/", "GET", None),
        ("/health", "GET", None),
        ("/model-info", "GET", None),
    ]
    
    for endpoint, method, data in endpoints:
        try:
            if method == "GET":
                response = requests.get(f"{base_url}{endpoint}")
            else:
                response = requests.post(f"{base_url}{endpoint}", json=data)
            
            print(f"\n{endpoint}:")
            print(f"  Status: {response.status_code}")
            if response.status_code == 200:
                print(f"  Response: {response.json()}")
            else:
                print(f"  Error: {response.text}")
                
        except requests.exceptions.ConnectionError:
            print(f"\n{endpoint}:")
            print("  ❌ Cannot connect. Is the API running?")
            print("  Run: uvicorn src.api.main:app --reload")
        except Exception as e:
            print(f"\n{endpoint}:")
            print(f"  ❌ Error: {e}")

if __name__ == "__main__":
    test_api_local()
