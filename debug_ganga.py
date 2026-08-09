import urllib.request
import urllib.parse
import json
import sys, io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def search_ganga():
    # 1. Search Nominatim directly for Ganga Hospital / Ganga Medical Centre in Coimbatore
    print("[DEBUG] Searching Nominatim for Ganga Hospital in Coimbatore...")
    queries = [
        "Ganga Hospital Coimbatore",
        "Ganga Medical Centre Coimbatore",
        "Ganga Hospital Mettupalayam Road Coimbatore"
    ]
    for q in queries:
        try:
            url = f"https://nominatim.openstreetmap.org/search?q={urllib.parse.quote(q)}&format=json&limit=5&addressdetails=1"
            req = urllib.request.Request(url, headers={'User-Agent': 'OrthopedicAI-App/2.0'})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode())
                print(f"  Query '{q}' returned {len(data)} items:")
                for item in data:
                    print(f"    -> Name: {item.get('display_name')} | Lat/Lng: ({item.get('lat')}, {item.get('lon')}) | Type: {item.get('type')}")
        except Exception as e:
            print(f"  Query '{q}' error: {e}")

    # 2. Search Overpass with specific name tag matching "Ganga" around Coimbatore (11.0018, 76.9628)
    print("\n[DEBUG] Searching Overpass for name containing 'Ganga'...")
    try:
        overpass_url = 'https://overpass-api.de/api/interpreter'
        op_query = """
        [out:json][timeout:15];
        (
          node["name"~"Ganga",i](around:50000, 11.0018, 76.9628);
          way["name"~"Ganga",i](around:50000, 11.0018, 76.9628);
          relation["name"~"Ganga",i](around:50000, 11.0018, 76.9628);
        );
        out center 20;
        """
        req = urllib.request.Request(overpass_url, data=op_query.encode('utf-8'), headers={'User-Agent': 'OrthopedicAI-App/2.0'})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode())
            elems = data.get('elements', [])
            print(f"  Overpass 'Ganga' query returned {len(elems)} items:")
            for e in elems:
                tags = e.get('tags', {})
                name = tags.get('name') or tags.get('name:en')
                lat = e.get('lat') or e.get('center', {}).get('lat')
                lng = e.get('lon') or e.get('center', {}).get('lon')
                print(f"    -> {name} | Pos: ({lat}, {lng}) | Tags: {tags}")
    except Exception as e:
        print(f"  Overpass query error: {e}")

if __name__ == '__main__':
    search_ganga()
