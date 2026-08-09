import urllib.request
import urllib.parse
import json
import sys, io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def test_terms():
    queries = [
        'orthopaedic hospital Coimbatore',
        'orthopaedics Coimbatore',
        'trauma hospital Coimbatore',
        'spine hospital Coimbatore',
        'arthroplasty Coimbatore'
    ]

    for q in queries:
        try:
            url = f"https://nominatim.openstreetmap.org/search?q={urllib.parse.quote(q)}&format=json&limit=10&addressdetails=1"
            req = urllib.request.Request(url, headers={'User-Agent': 'OrthopedicAI-App/3.0'})
            with urllib.request.urlopen(req, timeout=8) as resp:
                items = json.loads(resp.read().decode())
                print(f"Query '{q}' returned {len(items)} items:")
                for it in items:
                    name = it.get('display_name', '').split(',')[0]
                    print(f"  -> {name}")
        except Exception as e:
            print(f"Query '{q}' error: {e}")

if __name__ == '__main__':
    test_terms()
