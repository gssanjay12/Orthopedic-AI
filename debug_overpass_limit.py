import urllib.request
import urllib.parse
import json
import sys, io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def test_overpass_without_truncation():
    overpass_url = "https://overpass-api.de/api/interpreter"
    # Target lat, lng for Coimbatore center
    lat, lng = 11.0018, 76.9628
    radius_m = 35000

    overpass_query = f"""
    [out:json][timeout:15];
    (
      node["amenity"="hospital"](around:{radius_m},{lat},{lng});
      way["amenity"="hospital"](around:{radius_m},{lat},{lng});
      relation["amenity"="hospital"](around:{radius_m},{lat},{lng});
      node["healthcare"="hospital"](around:{radius_m},{lat},{lng});
      way["healthcare"="hospital"](around:{radius_m},{lat},{lng});
      node["healthcare"="clinic"](around:{radius_m},{lat},{lng});
      way["healthcare"="clinic"](around:{radius_m},{lat},{lng});
      node["building"="hospital"](around:{radius_m},{lat},{lng});
      way["building"="hospital"](around:{radius_m},{lat},{lng});
    );
    out center 150;
    """
    req = urllib.request.Request(
        overpass_url,
        data=overpass_query.encode('utf-8'),
        headers={'User-Agent': 'OrthopedicAI-App/3.0'}
    )
    with urllib.request.urlopen(req, timeout=12) as response:
        data = json.loads(response.read().decode())
        elements = data.get('elements', [])
        print(f"Untruncated Overpass returned {len(elements)} total elements:")
        ganga_found = False
        for elem in elements:
            tags = elem.get('tags', {})
            name = tags.get('name') or tags.get('name:en') or tags.get('official_name') or ''
            if 'ganga' in name.lower():
                ganga_found = True
                print(f"  >>> FOUND GANGA: '{name}' | center: {elem.get('center') or elem.get('lat')}")
        
        if not ganga_found:
            print("  [NOT FOUND IN OVERPASS AMENITY=HOSPITAL] Checking all medical nodes/ways...")

if __name__ == '__main__':
    test_overpass_without_truncation()
