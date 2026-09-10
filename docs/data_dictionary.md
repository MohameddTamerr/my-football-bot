# Football Analytics Platform — Data Dictionary

This document provides a technical column specification for all datasets processed across the project lifecycle.

---

## 1. Club & Squad Data

### `clubs.csv` / `club_cleaned.csv`
- `club_id` (*int*): Unique identifier assigned by Transfermarkt.
- `club_name` (*string*): Standardized club display name.
- `competition_id` (*string*): Code of the primary league/tournament (e.g., `GB1` for Premier League, `ES1` for La Liga).
- `season` (*int*): Season year identifier.

### `club_profiles.csv` / `club_profiles_cleaned.csv`
- `id` (*int*): Unique club identifier (joins with `club_id`).
- `name` (*string*): Official registered name of the football club.
- `league_id` / `league_name` (*string*): League designation.
- `league_tier` (*int*): Domestic competition tier (1 = top flight).
- `squad_size` (*int*): Total registered first-team players.
- `squad_averageAge` (*float*): Average age of squad members.
- `squad_foreigners` (*int*): Number of foreign players registered.
- `squad_nationalTeamPlayers` (*int*): Number of active international players.
- `club_market_eur` (*float*): Total squad market valuation in EUR.
- `transfer_record_eur` (*float*): Highest single incoming transfer fee paid in EUR.

---

## 2. Player Data

### `players.csv` / `players_cleaned.csv`
- `id` (*int*): Unique Transfermarkt player ID.
- `name` (*string*): Full player name.
- `currentClub` (*string*): Current registered club.
- `club_id` (*int*): Current club ID (joins with `clubs.club_id`).
- `position` (*string*): Categorical position (Goalkeeper, Defender, Midfielder, Attack).
- `age` (*int*): Player age in years.
- `height` (*float*): Height in meters (missing values imputed by position median).
- `foot` (*string*): Preferred kicking foot (left, right, both).
- `nationality` (*string*): Primary country of sporting citizenship.
- `marketValue` (*float*): Transfermarkt estimated market valuation in EUR.
- `season` (*int*): Season record timestamp.

### `injuries_data.csv` / `injuries_data_cleaned.csv`
- `id` / `player_id` (*int*): Player ID (joins with `players.id`).
- `injury` (*string*): Medical classification of injury (e.g., Hamstring, ACL, Ankle).
- `fromDate` (*date*): Injury onset date (`YYYY-MM-DD`).
- `untilDate` (*date*): Return-to-training / match fitness date (`YYYY-MM-DD`).
- `days` (*int*): Total duration of absence in calendar days.
- `gamesMissed` (*int*): Competitive matches missed during absence.
- `season` (*string*): Season of occurrence.

---

## 3. Match Data

### `matches.csv` / `matches_cleaned.csv`
- `match_id` (*int*): Unique match identifier.
- `date` (*date*): Match kickoff date.
- `home_club` / `home_club_id` (*string / int*): Hosting club metadata.
- `away_club` / `away_club_id` (*string / int*): Visiting club metadata.
- `result` (*string*): Match score string (e.g., `2:1`).
- `h_score` (*int*): Home team final goals scored.
- `a_score` (*int*): Away team final goals scored.
- `type` (*string*): Competition type (e.g., League, Domestic Cup).

### `matches_featured.csv` (Feature-Engineered Output)
- `market_value_difference` (*float*): $	ext{Home Market Value} - 	ext{Away Market Value}$.
- `home_points_last5` / `away_points_last5` (*int*): Points gathered over last 5 competitive fixtures.
- `points_difference_last5` (*int*): Recent form points differential.
- `home_goals_last5` / `away_goals_last5` (*int*): Goals scored in preceding 5 matches.
- `goals_difference_last5` (*int*): Goal scoring differential in recent window.
- `momentum_difference` (*float*): Exponentially weighted recent form index differential.
- `is_cold_start` (*binary*): Flag indicating early season fixtures (<5 games played).

---

## 4. In-Match Granular Statistics (Sofascore)

### `sofascore_match_player_stats_cleaned.csv`
- `match_id` (*int*): Match identifier.
- `sofascore_player_id` (*int*): Sofascore unique player key.
- `minutes_played` (*int*): On-pitch match duration.
- `rating_imputed` (*float*): Match performance rating (scale 3.0–10.0, median-imputed for low minutes).
- `goals` / `goal_assist` (*int*): Direct goal involvements.
- `xg_imputed` (*float*): Expected Goals ($xG$).
- `xa_imputed` (*float*): Expected Assists ($xA$).
- `total_pass` / `accurate_pass` (*int*): Passing volume and precision.
- `key_pass` (*int*): Passes leading directly to a shot on target.
- `total_tackle` / `won_tackle` (*int*): Defensive tackling output.
- `duel_won` / `duel_lost` (*int*): Ground and aerial physical contest outcomes.

### `sofascore_match_team_stats_cleaned.csv`
- `match_id` (*int*): Match identifier.
- `team_id` (*int*): Team identifier.
- `is_home` (*binary*): Boolean indicating home venue status.
- `goals_for` / `goals_against` (*int*): Match scoreline.
- `ball_possession` (*float*): Percentage share of match possession.
- `expected_goals` (*float*): Team aggregate $xG$.
- `shots` / `shots_on_target` (*int*): Shooting volume and accuracy.
- `clean_sheet` (*binary*): Boolean indicating zero goals conceded.
- `fouls` / `yellow_cards` / `red_cards` (*int*): Disciplinary metrics.
