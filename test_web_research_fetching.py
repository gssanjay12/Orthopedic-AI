import urllib.request
import urllib.parse
import json
import re
import sys, io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def test_duckduckgo_lite(query):
    print(f"\nTesting DDG Lite for '{query}'...")
    try:
        url = "https://lite.duckduckgo.com/lite/"
        data = urllib.parse.urlencode({'q': query}).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36'
        })
        with urllib.request.urlopen(req, timeout=8) as response:
            html = response.read().decode('utf-8', errors='ignore')
            # Extract links and snippets
            links = re.findall(r'<a href="([^"]+)" class=\'result-snippet\'>(.*?)</a>', html, re.DOTALL)
            print(f"  DDG Lite returned {len(links)} links.")
            for href, text in links[:5]:
                clean_text = re.sub(r'<[^>]+>', '', text).strip()
                print(f"    -> {clean_text[:100]}")
    except Exception as e:
        print(f"  DDG Lite error: {e}")

def test_nominatim_multi_search(city):
    print(f"\nTesting Nominatim Multi Search for city '{city}'...")
    queries = [
        f"orthopedic hospital {city}",
        f"orthopaedic hospital {city}",
        f"trauma hospital {city}",
        f"bone joint hospital {city}",
        f"spine hospital {city}",
        f"ganga hospital {city}",
        f"hospital {city}"
    ]
    candidates = []
    for q in queries:
        try:
            url = f"https://nominatim.openstreetmap.org/search?q={urllib.parse.quote(q)}&format=json&limit=10&addressdetails=1"
            req = urllib.request.Request(url, headers={'User-Agent': 'OrthopedicAI-App/3.0'})
            with urllib.request.urlopen(req, timeout=6) as response:
                items = json.loads(response.read().decode())
                for item in items:
                    name = item.get('display_name', '').split(',')[0].strip()
                    if name:
                        candidates.append((name, q))
        except Exception as e:
            print(f"  Query '{q}' error: {e}")

    print(f"  Total Candidates Discovered: {len(candidates)}")
    for name, q in candidates:
        if 'ganga' in name.lower() or 'ortho' in name.lower() or 'bone' in name.lower():
            print(f"    >>> MATCH: '{name}' (via query '{q}')")

if __name__ == '__main__':
    test_duckduckgo_lite("best orthopedic hospitals in Coimbatore")
    test_nominatim_multi_search("Coimbatore")
