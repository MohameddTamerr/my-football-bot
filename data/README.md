# Dataset Documentation & Data Dictionary

This directory contains data artifacts and representative sample datasets supporting the **European Football Analytics & Prediction Platform**.

---

## 1. Overview & Data Publishing Strategy

Due to file size constraints and third-party data repository guidelines, full historical datasets (spanning over 600,000 match events and 160+ MB) are not committed directly to Git.

Instead, this repository provides:
- **`data/sample/`**: 1,000-row representative sample datasets for every processed table, preserving exact schemas, column names, and data types.
- **`data/upcoming_matches.csv`**: Pre-computed fixture features used by the Streamlit application and Telegram bot for live inferencing.

---

## 2. Sample Datasets Inventory (`data/sample/`)

| File Name | Sample Rows | Columns | Description & Scope | Primary Key / Foreign Keys |
| :--- | :---: | :---: | :--- | :--- |
| `clubs_sample.csv` | 1,000 | 4 | Club names, unique identifiers, and competition mapping. | `club_id`, `competition_id` |
| `club_profiles_sample.csv` | 1,000 | 34 | Squad financials, total market value, average squad age, and foreigner ratio. | `id` (maps to `club_id`), `league_id` |
| `players_sample.csv` | 1,000 | 17 | Player demographics, position, foot, height, nationality, and market value. | `id` (`player_id`), `club_id` |
| `matches_sample.csv` | 1,000 | 8 | Fixture records, dates, home/away club IDs, and match scores. | `match_id`, `home_club_id`, `away_club_id` |
| `injuries_sample.csv` | 1,000 | 8 | Historical player injury logs, dates out, games missed, and injury type. | `player_id`, `season` |
| `standings_sample.csv` | 1,000 | 12 | League standings tables, points, wins, draws, losses, and goal differences. | `club_id`, `competition_id`, `season_id` |
| `player_stats_sample.csv` | 1,000 | 55 | Granular in-match player event stats (ratings, xG, xA, touches, tackles, duels). | `match_id`, `sofascore_player_id` |
| `team_stats_sample.csv` | 1,000 | 46 | Team match performance (possession, shots on target, saves, rolling form). | `match_id`, `team_id` |
| `match_lineups_sample.csv` | 1,000 | 8 | Starting XI lineups, substitution minutes, and goalkeeper flags. | `match_id`, `player_id` |
| `match_metadata_sample.csv` | 1,000 | 3 | Match attendance figures and referee designations. | `match_id` |

---

## 3. Key Relationships & Entity Joins

```
[ clubs.csv ] (club_id) ────────┬─────── (club_id) [ players.csv ]
                                │                    │ (player_id)
                                │                    ▼
                                ├─────── (player_id) [ injuries_data.csv ]
                                │
                                ├─────── (club_id) [ club_profiles.csv ]
                                │
                                ├─────── (club_id) [ standings.csv ]
                                │
                                └─────── (home_club_id / away_club_id)
                                                     │
                                                     ▼
                                            [ matches.csv ] (match_id)
                                                     │
                                ┌────────────────────┼────────────────────┐
                                ▼                    ▼                    ▼
                    [ match_lineups.csv ]  [ sofascore_team_stats ]  [ sofascore_player_stats ]
```

---

## 4. Full Dataset Scale (Historical Pipeline)

When executing full notebook transformations, the underlying data spans:
- **Player Profiles:** 55,386 records across major European competitions.
- **Match Fixtures:** 24,685 matches.
- **Player Match Event Stats:** 611,223 rows with 55 detailed technical metrics.
- **Team Match Event Stats:** 32,298 team-match performances.
- **Injury Records:** 91,119 recorded injury spells.
- **Clubs & Profiles:** 2,324 clubs across tiers and seasons.

---

## 5. Data Sources & Attribution

- **Transfermarkt:** Historical squad rosters, player market values, injury tracking, and transfer records.
- **Sofascore:** Match-level statistics, player ratings, expected goals ($xG$), and expected assists ($xA$).
- **football-data.org:** Real-time fixture scheduling and live competition tables.

> **Disclaimer:** This dataset is curated for academic, research, and portfolio demonstration purposes. This project is not affiliated with, endorsed by, or sponsored by Transfermarkt, Sofascore, or football-data.org.
