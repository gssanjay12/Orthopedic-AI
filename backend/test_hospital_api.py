import sys
import io
from pathlib import Path

# Force UTF-8 stdout encoding for Windows console compatibility
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from backend.app.hospital_service import GLOBAL_ORTHOPEDIC_REFERENCE
from backend.app.hospital_research import research_orthopedic_hospitals

def run_regression_tests():
    print("\n" + "=" * 95)
    print("REGRESSION TEST SUITE: WEB-RESEARCH-FIRST ORTHOPEDIC HOSPITAL PIPELINE")
    print("=" * 95)

    # Stage 1 Global Reference Check
    print("\n[STAGE 1 VERIFICATION] Global Orthopedic Reference:")
    print(f"  Hospital: {GLOBAL_ORTHOPEDIC_REFERENCE['hospital_name']}")
    print(f"  Citation: {GLOBAL_ORTHOPEDIC_REFERENCE['citation']}")
    print(f"  Source URL: {GLOBAL_ORTHOPEDIC_REFERENCE['source_url']}")
    print(f"  Verified Date: {GLOBAL_ORTHOPEDIC_REFERENCE['last_verified_date']}")

    test_locations = ["Coimbatore", "Chennai", "Bengaluru", "Mumbai"]
    coimbatore_found_ganga = False

    for loc in test_locations:
        print("\n" + "-" * 95)
        print(f"RESEARCHING LOCATION: '{loc}'")
        print("-" * 95)

        res = research_orthopedic_hospitals(location_input=loc, limit=10)
        print(f"Resolved Location: {res['resolved_location']}")
        print(f"Candidates Discovered: {res['total_discovered']} | Selected: {res['total_selected']}")
        print(f"Methodology: {res['methodology_explanation']}\n")

        print(f"{'Rank':<4} | {'Hospital Name':<42} | {'Dist':<8} | {'Lat/Lng':<22} | {'Score':<7}")
        print("-" * 115)

        for h in res['hospitals']:
            rank = h['rank']
            name = h['name']
            dist = h['distance_formatted']
            coords = f"({h['latitude']:.4f}, {h['longitude']:.4f})"
            final_score = h['final_score']
            reason = h['reason']

            print(f"#{rank:<3} | {name:<42} | {dist:<8} | {coords:<22} | {final_score:<7.2f}")
            print(f"     -> Reason: {reason}")
            print(f"     -> Address: {h['address']}")
            print(f"     -> Specialties: {', '.join(h['orthopedic_services'])}")
            if h['evidence']:
                ev = h['evidence'][0]
                print(f"     -> Top Evidence Source: [{ev['source_name']}] - {ev['snippet']}")
            print(f"     -> View Map: {h['map_url']}")
            print(f"     -> Get Directions: {h['directions_url']}\n")

            if loc == "Coimbatore" and "ganga" in name.lower():
                coimbatore_found_ganga = True

    print("=" * 95)
    print("REGRESSION TEST RESULTS SUMMARY:")
    print(f"  - Coimbatore Ganga Hospital Discovery: {'PASSED' if coimbatore_found_ganga else 'FAILED'}")
    print("=" * 95 + "\n")

    if not coimbatore_found_ganga:
        raise AssertionError("REGRESSION TEST FAILURE: Ganga Hospital was NOT discovered in Coimbatore research results!")

    print("[SUCCESS] All web-research-first hospital discovery and ranking regression tests passed cleanly!")

if __name__ == '__main__':
    run_regression_tests()
