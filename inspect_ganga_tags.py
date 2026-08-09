import urllib.request
import urllib.parse
import json
import sys, io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def inspect_ganga_osm_tags():
    overpass_url = "https://overpass-api.de/api/interpreter"
    # Search for name containing Ganga around 11.02, 76.95
    query = """
    [out:json][timeout:15];
    (
      node["name"~"Ganga",i](10.9, 76.8, 11.2, 77.1);
      way["name"~"Ganga",i](10.9, 76.8, 11.2, 77.1);
      relation["name"~"Ganga",i](10.9, 76.8, 11.2, 77.1);
    );
    out center;
    """
    req = urllib.request.Request(
        overpass_url,
        data=query.encode('utf-8'),
        headers={'User-Agent': 'OrthopedicAI-App/3.0'}
    )
    with urllib.request.urlopen(req, timeout=12) as response:
        data = json.loads(response.read().decode())
        elements = data.get('elements', [])
        print(f"Ganga bounding box query returned {len(elements)} elements:")
        for elem in elements:
            tags = elem.get('tags', {})
            name = tags.get('name') or tags.get('name:en')
            print(f"  Element Type: {elem['type']} | Name: '{name}'")
            print(f"    Tags: {tags}")

if __name__ == '__main__':
    inspect_ganga_osm_tags()
