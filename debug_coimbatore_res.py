import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT_DIR))
from backend.app.hospital_research import research_orthopedic_hospitals

def main():
    res = research_orthopedic_hospitals('Coimbatore', limit=15)
    print(f"Resolved Location: {res['resolved_location']}")
    print(f"Total Discovered: {res['total_discovered']} | Selected: {res['total_selected']}\n")
    for h in res['hospitals']:
        print(f"Rank #{h['rank']} | {h['name']} | Dist: {h['distance_formatted']} | Score: {h['final_score']}")

if __name__ == '__main__':
    main()
