import os
import requests

# Returns current Premier League standings as JSON.
def get_pl_standings():
    api_key = os.getenv("FOOTBALL_DATA_API_KEY")
    headers = {"X-Auth-Token": api_key}
    url = "https://api.football-data.org/v4/competitions/PL/standings"
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Error fetching standings: {response.status_code}")
        return None

# Returns current top scorers in the Premier League as JSON.
def get_pl_top_scorers():
    api_key = os.getenv("FOOTBALL_DATA_API_KEY")
    headers = {"X-Auth-Token": api_key}
    url = "https://api.football-data.org/v4/competitions/PL/scorers"
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Error fetching top scorers: {response.status_code}")
        return None

# Returns current matches in the Premier League as JSON.
def get_pl_matches():
    api_key = os.getenv("FOOTBALL_DATA_API_KEY")
    headers = {"X-Auth-Token": api_key}
    url = "https://api.football-data.org/v4/competitions/PL/matches"
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Error fetching matches: {response.status_code}")
        return None