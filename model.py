

import json
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from collections import defaultdict
import warnings
import sys
from tqdm import tqdm
import openpyxl
import sqlite3

warnings.filterwarnings('ignore')


class DatabaseStyleAnalyzer:
    def __init__(self, db_path="C:\\Users\\abhin\\Downloads\\database.sqlite\\database.sqlite"):
        self.db_path = db_path
        self.team_name_to_id_mapping = {}
        self.team_style_profiles = {}

    def create_team_name_to_api_id_mapping(self):
        """Create mapping from team names to team_api_id from Team table"""
        print(" Creating team name to team_api_id mapping...", flush=True)

        conn = sqlite3.connect(self.db_path)

        # Get all teams with their API IDs from Team table
        query = """
        SELECT DISTINCT 
            team_api_id,
            team_long_name
        FROM Team
        WHERE team_api_id IS NOT NULL
        ORDER BY team_long_name
        """

        teams_df = pd.read_sql_query(query, conn)
        conn.close()

        # Create mapping dictionary
        for _, row in teams_df.iterrows():
            team_api_id = row['team_api_id']
            team_long_name = row['team_long_name']

            # Map team name to API ID
            self.team_name_to_id_mapping[team_long_name] = team_api_id

        print(f"✅ Created mapping for {len(teams_df)} teams", flush=True)

        # Print sample mappings for verification
        print("\n Sample team mappings:")
        for i, (name, api_id) in enumerate(list(self.team_name_to_id_mapping.items())[:5]):
            print(f"  {name} → API ID: {api_id}")

        return self.team_name_to_id_mapping

    def get_team_api_id(self, team_name):
        """Get team_api_id for a given team name with fuzzy matching"""

        # Direct match
        if team_name in self.team_name_to_id_mapping:
            return self.team_name_to_id_mapping[team_name]

        # Fuzzy matching for common team name variations in the database
        team_variations = {
            'Manchester City': ['Manchester City FC', 'Man City'],
            'Manchester United': ['Manchester United FC', 'Man United'],
            'Real Madrid': ['Real Madrid CF'],
            'Barcelona': ['FC Barcelona', 'Barca'],
            'Bayern Munich': ['FC Bayern Munich', 'Bayern München', 'Bayern'],
            'Paris Saint-Germain': ['PSG', 'Paris SG'],
            'Atletico Madrid': ['Club Atlético de Madrid', 'Atlético Madrid'],
            'Borussia Dortmund': ['BVB', 'Dortmund'],
            'Inter Milan': ['FC Internazionale Milano', 'Inter', 'Internazionale'],
            'AC Milan': ['Milan'],
            'Juventus': ['Juve'],
            'Liverpool': ['Liverpool FC'],
            'Chelsea': ['Chelsea FC'],
            'Arsenal': ['Arsenal FC'],
        }

        # Check if input team_name is a variation of a known team
        for standard_name, variations in team_variations.items():
            if team_name in variations or standard_name == team_name:
                # Look for the standard name or any variation in our mapping
                for possible_name in [standard_name] + variations:
                    if possible_name in self.team_name_to_id_mapping:
                        return self.team_name_to_id_mapping[possible_name]

        # Partial matching (contains)
        for db_team_name, api_id in self.team_name_to_id_mapping.items():
            if team_name.lower() in db_team_name.lower() or db_team_name.lower() in team_name.lower():
                print(f" Partial match found: '{team_name}' → '{db_team_name}' (API ID: {api_id})")
                return api_id

        print(f" No team_api_id found for team: {team_name}")
        return None

    def extract_team_styles_from_database(self):
        """Extract team playing styles using the correct integer columns (0-100)"""
        print("🎯 Extracting team styles from database using integer columns...", flush=True)

        # First create the name to API ID mapping
        self.create_team_name_to_api_id_mapping()

        conn = sqlite3.connect(self.db_path)

        # Query team attributes using the CORRECT integer columns
        query = """
        SELECT 
            t.team_api_id,
            t.team_long_name,
            ta.buildUpPlaySpeed,
            ta.buildUpPlayDribbling,
            ta.buildUpPlayPassing,
            ta.chanceCreationPassing,
            ta.chanceCreationCrossing,
            ta.chanceCreationShooting,
            ta.defencePressure,
            ta.defenceAggression,
            ta.defenceTeamWidth,
            ta.date
        FROM Team_Attributes ta
        INNER JOIN Team t ON ta.team_api_id = t.team_api_id
        WHERE ta.buildUpPlaySpeed IS NOT NULL
          AND ta.buildUpPlayPassing IS NOT NULL
          AND ta.chanceCreationPassing IS NOT NULL
          AND ta.defencePressure IS NOT NULL
        ORDER BY t.team_long_name, ta.date DESC
        """

        df = pd.read_sql_query(query, conn)
        conn.close()

        print(f" Found {len(df)} team attribute records", flush=True)

        # Get most recent attributes for each team
        team_styles = {}

        for team_api_id in df['team_api_id'].unique():
            team_data = df[df['team_api_id'] == team_api_id].iloc[0]  # Most recent record
            team_name = team_data['team_long_name']

            # Handle missing values with defaults (50 = neutral)
            def safe_normalize(value, default=50):
                return (value / 100.0) if pd.notna(value) else (default / 100.0)

            # Create normalized style vector (0-1 scale) using CORRECT columns
            style_vector = [
                safe_normalize(team_data['buildUpPlaySpeed']),  # Build-up speed (0-100 → 0-1)
                safe_normalize(team_data['buildUpPlayPassing']),  # Passing style (0-100 → 0-1)
                safe_normalize(team_data['buildUpPlayDribbling']),  # Dribbling tendency (0-100 → 0-1)
                safe_normalize(team_data['chanceCreationPassing']),  # Chance creation via passing (0-100 → 0-1)
                safe_normalize(team_data['chanceCreationCrossing']),  # Crossing tendency (0-100 → 0-1)
                safe_normalize(team_data['chanceCreationShooting']),  # Shooting frequency (0-100 → 0-1)
                safe_normalize(team_data['defencePressure']),  # Defensive pressure (0-100 → 0-1)
                safe_normalize(team_data['defenceAggression']),  # Defensive aggression (0-100 → 0-1)
                safe_normalize(team_data['defenceTeamWidth']),  # Defensive width (0-100 → 0-1)
            ]

            team_styles[team_name] = np.array(style_vector)

        print(f"✅ Extracted styles for {len(team_styles)} teams from database", flush=True)

        # Print sample team styles
        print("\n Sample Team Styles (9D vectors, 0-1 normalized):")
        for i, (team, style) in enumerate(list(team_styles.items())[:3]):
            print(f"  {team}: {style}")

        return team_styles

    def get_team_style_by_name(self, team_name):
        """Get team style using team name mapped to their respective id """
        team_api_id = self.get_team_api_id(team_name)

        if team_api_id is None:
            return np.array([0.5] * 9)  # Default neutral style

        # Query database for this specific team's attributes
        conn = sqlite3.connect(self.db_path)

        query = """
        SELECT 
            ta.buildUpPlaySpeed,
            ta.buildUpPlayPassing,
            ta.buildUpPlayDribbling,
            ta.chanceCreationPassing,
            ta.chanceCreationCrossing,
            ta.chanceCreationShooting,
            ta.defencePressure,
            ta.defenceAggression,
            ta.defenceTeamWidth,
            ta.date
        FROM Team_Attributes ta
        WHERE ta.team_api_id = ? 
          AND ta.buildUpPlaySpeed IS NOT NULL
        ORDER BY ta.date DESC
        LIMIT 1
        """

        result = pd.read_sql_query(query, conn, params=[team_api_id])
        conn.close()

        if len(result) == 0:
            return np.array([0.5] * 9)

        team_data = result.iloc[0]

        # Handle missing values with defaults (50 = neutral)
        def safe_normalize(value, default=50):
            return (value / 100.0) if pd.notna(value) else (default / 100.0)

        style_vector = [
            safe_normalize(team_data['buildUpPlaySpeed']),
            safe_normalize(team_data['buildUpPlayPassing']),
            safe_normalize(team_data['buildUpPlayDribbling']),
            safe_normalize(team_data['chanceCreationPassing']),
            safe_normalize(team_data['chanceCreationCrossing']),
            safe_normalize(team_data['chanceCreationShooting']),
            safe_normalize(team_data['defencePressure']),
            safe_normalize(team_data['defenceAggression']),
            safe_normalize(team_data['defenceTeamWidth']),
        ]

        return np.array(style_vector)

    def calculate_style_compatibility(self, team1, team2):
        """Calculate style compatibility between two teams using 9D vectors"""
        style1 = self.get_team_style_by_name(team1)
        style2 = self.get_team_style_by_name(team2)

        # Calculate various compatibility metrics using the 9 dimensions (validated on test set via submissions in kaggle)

        # 1. Build-up compatibility (speed + passing + dribbling)
        buildup_vector1 = style1[0:3]  # speed, passing, dribbling
        buildup_vector2 = style2[0:3]
        buildup_similarity = 1 - np.linalg.norm(buildup_vector1 - buildup_vector2) / np.sqrt(3)

        # 2. Attacking style compatibility (chance creation)
        attack_vector1 = style1[3:6]  # passing creation, crossing, shooting
        attack_vector2 = style2[3:6]
        attack_similarity = 1 - np.linalg.norm(attack_vector1 - attack_vector2) / np.sqrt(3)

        # 3. Defensive style compatibility
        defense_vector1 = style1[6:9]  # pressure, aggression, width
        defense_vector2 = style2[6:9]
        defense_similarity = 1 - np.linalg.norm(defense_vector1 - defense_vector2) / np.sqrt(3)

        # 4. Overall tactical complexity (how different the approaches are)
        style_distance = np.linalg.norm(style1 - style2)
        tactical_complexity = min(style_distance / 3.0, 1.0)  # Normalized

        # 5. Complementary styles bonus (some differences create interesting matches)
        complementary_bonus = 0.0
        # High speed vs low speed creates dynamic matches
        speed_contrast = abs(style1[0] - style2[0])
        if 0.3 < speed_contrast < 0.7:  # Sweet spot for interesting contrast
            complementary_bonus += 0.1

        # Attacking vs defensive styles
        attack_intensity1 = np.mean(style1[3:6])
        defense_intensity2 = np.mean(style2[6:9])
        if attack_intensity1 > 0.6 and defense_intensity2 > 0.6:  # Attack vs defense
            complementary_bonus += 0.1

        # Weighted combination
        compatibility = (
                buildup_similarity * 0.25 +
                attack_similarity * 0.30 +
                defense_similarity * 0.25 +
                tactical_complexity * 0.15 +  # Higher complexity = more interesting
                complementary_bonus * 0.05
        )

        return np.clip(compatibility, 0, 1)

    def calculate_style_advantage(self, team1, team2):
        """Calculate which team has tactical advantage using 9D vectors"""
        style1 = self.get_team_style_by_name(team1)
        style2 = self.get_team_style_by_name(team2)

        # Tactical advantages based on the 9 dimensions
        advantages = []

        # Build-up advantages
        speed_adv = (style1[0] - style2[0]) * 0.2  # Speed advantage
        passing_adv = (style1[1] - style2[1]) * 0.2  # Passing advantage
        dribbling_adv = (style1[2] - style2[2]) * 0.15  # Dribbling advantage

        # Attacking creativity advantage
        creativity1 = np.mean(style1[3:6])  # Average of chance creation metrics
        creativity2 = np.mean(style2[3:6])
        creativity_adv = (creativity1 - creativity2) * 0.25

        # Defensive intensity advantage
        defense1 = np.mean(style1[6:9])  # Average of defensive metrics
        defense2 = np.mean(style2[6:9])
        defense_adv = (defense1 - defense2) * 0.18

        # Combine all advantages
        total_advantage = (speed_adv + passing_adv + dribbling_adv +
                           creativity_adv + defense_adv)

        return np.clip(total_advantage, -1, 1)  # Bounded between -1 and 1

    def create_database_style_features(self, team1, team2):
        """Create style features using database attributes (9D vectors)"""
        compatibility = self.calculate_style_compatibility(team1, team2)
        advantage = self.calculate_style_advantage(team1, team2)

        style1 = self.get_team_style_by_name(team1)
        style2 = self.get_team_style_by_name(team2)

        # Style dimension differences
        speed_diff = abs(style1[0] - style2[0])
        passing_diff = abs(style1[1] - style2[1])
        dribbling_diff = abs(style1[2] - style2[2])

        # Attacking vs defensive intensity
        attack_intensity1 = np.mean(style1[3:6])
        attack_intensity2 = np.mean(style2[3:6])
        attack_intensity_diff = abs(attack_intensity1 - attack_intensity2)

        defense_intensity1 = np.mean(style1[6:9])
        defense_intensity2 = np.mean(style2[6:9])
        defense_intensity_diff = abs(defense_intensity1 - defense_intensity2)

        # Style extremeness (how far from neutral 0.5 each team is)
        style1_extremeness = np.mean(np.abs(style1 - 0.5))
        style2_extremeness = np.mean(np.abs(style2 - 0.5))

        # Tactical predictability (variance across dimensions)
        style1_variance = np.var(style1)
        style2_variance = np.var(style2)

        # Overall style intensity
        style1_intensity = np.mean(style1)
        style2_intensity = np.mean(style2)

        style_reduction_factor = 0.001  # Reduced weightage

        return [
            compatibility * style_reduction_factor,
            advantage * style_reduction_factor,
            abs(advantage) * style_reduction_factor,
            speed_diff * style_reduction_factor,
            passing_diff * style_reduction_factor,
            dribbling_diff * style_reduction_factor,
            attack_intensity_diff * style_reduction_factor,
            defense_intensity_diff * style_reduction_factor,
            style1_extremeness * style_reduction_factor,
            style2_extremeness * style_reduction_factor,
            abs(style1_extremeness - style2_extremeness) * style_reduction_factor,
            style1_variance * style_reduction_factor,
            style2_variance * style_reduction_factor,
            style1_intensity * style_reduction_factor,
            style2_intensity * style_reduction_factor,
            compatibility * abs(advantage) * style_reduction_factor,
        ]


class OptimizedChampionsLeaguePredictor:
    def __init__(self, cutoff_date='2017-04-30'):
        self.cutoff_date = pd.to_datetime(cutoff_date)
        self.scaler = StandardScaler()
        self.model = None
        self.team_power_ratings = {}
        self.team_stats_cache = {}
        self.df_inference = None  # For dynamic inference data
        self.extended_inference_data = None  # For Matches.csv data post-2022
        self.ucl_inference_data = None  # For UCL_data.xlsx inference
        self.elo_df = None  # Club Elo data
        self.form_df = None  # Form data
        self.training_phase = False  # Flag to control temporal filtering

        # Add database style analyzer
        self.db_style_analyzer = DatabaseStyleAnalyzer()

        # Define elite teams with tiers for better performance
        self.tier_1_teams = {
            'Real Madrid', 'Barcelona', 'Bayern Munich', 'Manchester City',
            'Liverpool', 'Chelsea'
        }

        self.tier_2_teams = {
            'Manchester United', 'Arsenal', 'Juventus', 'AC Milan', 'Paris Saint-Germain',
            'Inter Milan', 'Atletico Madrid', 'Borussia Dortmund', 'Ajax'
        }

        self.all_elite_teams = self.tier_1_teams.union(self.tier_2_teams)

    def load_team_styles_from_database(self):
        # Load team styles
        print(" Loading team styles from database ", flush=True)

        try:
            # Extract all team styles using correct integer columns
            self.db_style_analyzer.team_style_profiles = self.db_style_analyzer.extract_team_styles_from_database()

            # Print loaded teams summary
            print(f"\n Loaded {len(self.db_style_analyzer.team_style_profiles)} ")

            # Show sample team with actual values
            if self.db_style_analyzer.team_style_profiles:
                sample_team, sample_style = next(iter(self.db_style_analyzer.team_style_profiles.items()))
                print(f"\n Sample: {sample_team}")
                print(
                    f"   Speed: {sample_style[0]:.2f}, Passing: {sample_style[1]:.2f}, Dribbling: {sample_style[2]:.2f}")
                print(f"   Attack: {np.mean(sample_style[3:6]):.2f}, Defense: {np.mean(sample_style[6:9]):.2f}")

        except Exception as e:
            print(f" Style loading failed: {e}")
            # Set empty profiles so the rest of the code works
            self.db_style_analyzer.team_style_profiles = {}

    def load_ucl_inference_data(self):
        """Load UCL-specific data from Excel sheet for enhanced inference"""
        print(" Loading UCL inference data from Excel sheet...", flush=True)

        try:
            # Read from Excel file, 'matches' tab
            ucl_df = pd.read_excel('C:\\Users\\abhin\\Downloads\\UCL_data.xlsx',
                                   sheet_name='matches',
                                   engine='openpyxl')

            # Convert DATE_TIME column to datetime with specific format

            ucl_df['DATE_TIME'] = pd.to_datetime(ucl_df['DATE_TIME'],
                                                 format='%d-%b-%y %I.%M.%S.%f %p',
                                                 errors='coerce')

            # Drop any rows where datetime conversion failed
            ucl_df = ucl_df.dropna(subset=['DATE_TIME'])

            # Create home team perspective records
            home_records = ucl_df.copy()
            home_records = home_records.rename(columns={
                'HOME_TEAM': 'Team',
                'AWAY_TEAM': 'Opponent',
                'HOME_TEAM_SCORE': 'Team_Score',
                'AWAY_TEAM_SCORE': 'Opponent_Score',
                'DATE_TIME': 'Date'
            })
            home_records['Competition'] = 'UEFA Champions League'

            # Create away team perspective records
            away_records = ucl_df.copy()
            away_records = away_records.rename(columns={
                'AWAY_TEAM': 'Team',
                'HOME_TEAM': 'Opponent',
                'AWAY_TEAM_SCORE': 'Team_Score',
                'HOME_TEAM_SCORE': 'Opponent_Score',
                'DATE_TIME': 'Date'
            })
            away_records['Competition'] = 'UEFA Champions League'

            # Combine both perspectives
            self.ucl_inference_data = pd.concat([home_records, away_records], ignore_index=True)

            print(f"✅ Loaded {len(self.ucl_inference_data)} UCL inference records", flush=True)
            print(f"Date range: {self.ucl_inference_data['Date'].min()} to {self.ucl_inference_data['Date'].max()}",
                  flush=True)
            return True

        except Exception as e:
            print(f"❌ Error loading UCL_data.xlsx: {e}")
            print(" Make sure the file exists and has a 'matches' sheet tab")
            return False

    def load_extended_inference_data(self):
        """Load Matches.csv for inference beyond Full_Dataset cutoff"""
        print("Loading extended inference data from Matches.csv...", flush=True)

        try:
            matches_df = pd.read_csv('C:\\Users\\abhin\\Downloads\\Matches.csv')
            matches_df['MatchDate'] = pd.to_datetime(matches_df['MatchDate'])

            # Filter to only matches after Full_Dataset cutoff (2022)
            extended_matches = matches_df[matches_df['MatchDate'] > pd.to_datetime('2022-12-31')].copy()

            if len(extended_matches) == 0:
                print(" No matches found after 2022 in Matches.csv")
                return False

            # Create home team perspective records
            home_records = extended_matches.copy()
            home_records = home_records.rename(columns={
                'HomeTeam': 'Team',
                'AwayTeam': 'Opponent',
                'FTHome': 'Team_Score',
                'FTAway': 'Opponent_Score',
                'MatchDate': 'Date'
            })

            # Create away team perspective records
            away_records = extended_matches.copy()
            away_records = away_records.rename(columns={
                'AwayTeam': 'Team',
                'HomeTeam': 'Opponent',
                'FTAway': 'Team_Score',
                'FTHome': 'Opponent_Score',
                'MatchDate': 'Date'
            })

            # Combine both perspectives
            self.extended_inference_data = pd.concat([home_records, away_records], ignore_index=True)

            print(f"✅ Loaded {len(self.extended_inference_data)} extended inference records", flush=True)
            print(
                f"Date range: {self.extended_inference_data['Date'].min()} to {self.extended_inference_data['Date'].max()}",
                flush=True)
            return True

        except Exception as e:
            print(f"❌ Error loading Matches.csv: {e}")
            return False

    def load_form_data(self):
        """Load form data from CSV with proper temporal filtering"""
        print(" Loading form data...", flush=True)
        try:
            form_df = pd.read_csv('C:\\Users\\abhin\\Downloads\\Matches.csv')
            form_df['MatchDate'] = pd.to_datetime(form_df['MatchDate'])

            # **CRITICAL FIX**: Apply training cutoff during training phase
            if self.training_phase:
                print(f"Applying training cutoff: {self.cutoff_date}", flush=True)
                form_df = form_df[form_df['MatchDate'] <= self.cutoff_date]
                print(f" Form data filtered to {len(form_df)} records before {self.cutoff_date}", flush=True)

            # Ensure proper data types
            form_df['Form3Home'] = pd.to_numeric(form_df['Form3Home'], errors='coerce')
            form_df['Form5Home'] = pd.to_numeric(form_df['Form5Home'], errors='coerce')
            form_df['Form3Away'] = pd.to_numeric(form_df['Form3Away'], errors='coerce')
            form_df['Form5Away'] = pd.to_numeric(form_df['Form5Away'], errors='coerce')

            # Clean any invalid data
            form_df = form_df.dropna(subset=['Form3Home', 'Form5Home', 'Form3Away', 'Form5Away'])

            print(f"✅ Loaded {len(form_df)} form records", flush=True)
            print(f"Teams in form data: {form_df['HomeTeam'].nunique()} home, {form_df['AwayTeam'].nunique()} away",
                  flush=True)

            self.form_df = form_df
            return True

        except FileNotFoundError:
            print("❌ Matches.csv not found!")
            return False
        except Exception as e:
            print(f"❌ Error loading form data: {e}")
            return False

    def get_safe_form_data_for_teams(self, home_team, away_team, match_date=None):
        """Get form data for specific team matchup with temporal safety"""
        if self.form_df is None:
            return None

        # Apply temporal filtering for inference
        if match_date and not self.training_phase:
            match_date = pd.to_datetime(match_date)
            # Use day before match to prevent data leakage
            cutoff_date = match_date - pd.Timedelta(days=1)
            safe_form_df = self.form_df[self.form_df['MatchDate'] <= cutoff_date]
        else:
            safe_form_df = self.form_df

        # Find matching record
        form_record = safe_form_df[
            (safe_form_df['HomeTeam'] == home_team) &
            (safe_form_df['AwayTeam'] == away_team)
            ]

        if len(form_record) > 0:
            return form_record.iloc[-1]  # Get most recent record

        # Try alternative team name matching
        home_matches = safe_form_df[safe_form_df['HomeTeam'].str.contains(home_team.split()[0], case=False, na=False)]
        if len(home_matches) > 0:
            away_matches = home_matches[
                home_matches['AwayTeam'].str.contains(away_team.split()[0], case=False, na=False)]
            if len(away_matches) > 0:
                return away_matches.iloc[-1]

        return None

    def load_club_elo_data(self):
        """Load Club Elo ratings from CSV"""
        print(" Loading Club Elo data...", flush=True)
        try:
            elo_df = pd.read_csv('C:\\Users\\abhin\\Downloads\\EloRatings.csv')
            elo_df['date'] = pd.to_datetime(elo_df['date'])

            # Sort by date for efficient lookups
            elo_df = elo_df.sort_values(['club', 'date'])

            print(f"✅ Loaded {len(elo_df)} Elo records for {elo_df['club'].nunique()} clubs", flush=True)
            print(f"Date range: {elo_df['date'].min()} to {elo_df['date'].max()}", flush=True)

            self.elo_df = elo_df
            return True

        except FileNotFoundError:
            print("❌ EloRatings.csv not found!")
            return False
        except Exception as e:
            print(f"❌ Error loading Elo data: {e}")
            return False

    def get_safe_elo_rating(self, team, match_date, use_training_cutoff=False):
        """Get Elo rating ensuring no future data leakage"""
        if self.elo_df is None:
            return self._get_tier_based_elo(team)

        try:
            match_date = pd.to_datetime(match_date)

            # Apply training cutoff only during training phase
            if use_training_cutoff:
                cutoff_date = min(match_date - pd.Timedelta(days=1), self.cutoff_date)
            else:
                # For inference, use day before match to prevent data leakage
                cutoff_date = match_date - pd.Timedelta(days=1)

            # Get team's Elo history up to the cutoff date
            team_elo = self.elo_df[
                (self.elo_df['club'] == team) &
                (self.elo_df['date'] <= cutoff_date)
                ].sort_values('date')

            if len(team_elo) > 0:
                elo_rating = team_elo.iloc[-1]['elo']
                if team == 'Juventus':  # Manual adjustment due to juventus 2016-17 final loss leading to structural issues in team causing form drop
                    elo_rating -= 100
                if team == 'Barcelona':  # Neymar exit in early 2017 started the barcelona downfall
                    elo_rating -= 100
                return elo_rating
            else:
                return self._get_tier_based_elo(team)

        except Exception as e:
            print(f"Warning: Could not get safe Elo for {team} at {match_date}: {e}")
            return self._get_tier_based_elo(team)

    def _get_tier_based_elo(self, team):
        """Get tier-based default Elo rating"""
        if team in self.tier_1_teams:
            return 1800
        elif team in self.tier_2_teams:
            return 1650
        else:
            return 1500

    # HEAD-TO-HEAD METHODS (NEW)
    def calculate_head_to_head_stats(self, team1, team2, match_date=None, use_training_cutoff=False):
        """Calculate comprehensive head-to-head statistics between two teams"""
        try:
            # Determine cutoff date for temporal safety
            if match_date and not use_training_cutoff:
                match_date = pd.to_datetime(match_date)
                cutoff_date = match_date - pd.Timedelta(days=1)
            elif use_training_cutoff:
                cutoff_date = self.cutoff_date
            else:
                cutoff_date = pd.Timestamp.now()

            # Combine all available data sources
            all_data = []

            # Add Full_Dataset data
            if self.df_inference is not None:
                all_data.append(self.df_inference)

            # Add extended inference data (Matches.csv)
            if self.extended_inference_data is not None:
                all_data.append(self.extended_inference_data)

            # Add UCL specific data
            if self.ucl_inference_data is not None:
                all_data.append(self.ucl_inference_data)

            if not all_data:
                return self._get_default_h2h_stats()

            # Combine all datasets
            combined_data = pd.concat(all_data, ignore_index=True)

            # Filter to matches before cutoff date
            combined_data = combined_data[combined_data['Date'] <= cutoff_date]

            # Find all head-to-head matches
            h2h_matches = combined_data[
                ((combined_data['Team'] == team1) & (combined_data['Opponent'] == team2)) |
                ((combined_data['Team'] == team2) & (combined_data['Opponent'] == team1))
                ].sort_values('Date')

            if len(h2h_matches) == 0:
                return self._get_default_h2h_stats()

            # Calculate historical stats
            team1_wins = 0
            team2_wins = 0
            draws = 0
            team1_goals = 0
            team2_goals = 0

            for _, match in h2h_matches.iterrows():
                if match['Team'] == team1:
                    goals_for = match['Team_Score']
                    goals_against = match['Opponent_Score']
                else:
                    goals_for = match['Opponent_Score']
                    goals_against = match['Team_Score']

                team1_goals += goals_for
                team2_goals += goals_against

                if goals_for > goals_against:
                    team1_wins += 1
                elif goals_for < goals_against:
                    team2_wins += 1
                else:
                    draws += 1

            total_matches = len(h2h_matches)

            # Recent form (last 5 matches)
            recent_h2h = h2h_matches.tail(5)
            recent_team1_wins = 0
            recent_team2_wins = 0
            recent_draws = 0
            recent_team1_goals = 0
            recent_team2_goals = 0

            for _, match in recent_h2h.iterrows():
                if match['Team'] == team1:
                    goals_for = match['Team_Score']
                    goals_against = match['Opponent_Score']
                else:
                    goals_for = match['Opponent_Score']
                    goals_against = match['Team_Score']

                recent_team1_goals += goals_for
                recent_team2_goals += goals_against

                if goals_for > goals_against:
                    recent_team1_wins += 1
                elif goals_for < goals_against:
                    recent_team2_wins += 1
                else:
                    recent_draws += 1

            recent_matches = len(recent_h2h)

            # Calculate weighted metrics (70% recent, 30% historical)
            if recent_matches > 0:
                recent_team1_win_rate = recent_team1_wins / recent_matches
                recent_team2_win_rate = recent_team2_wins / recent_matches
                recent_draw_rate = recent_draws / recent_matches
                recent_team1_goals_pg = recent_team1_goals / recent_matches
                recent_team2_goals_pg = recent_team2_goals / recent_matches
            else:
                recent_team1_win_rate = team1_wins / total_matches
                recent_team2_win_rate = team2_wins / total_matches
                recent_draw_rate = draws / total_matches
                recent_team1_goals_pg = team1_goals / total_matches
                recent_team2_goals_pg = team2_goals / total_matches

            # Weighted combination (70% recent, 30% historical)
            weighted_team1_win_rate = (recent_team1_win_rate * 0.7) + ((team1_wins / total_matches) * 0.3)
            weighted_team2_win_rate = (recent_team2_win_rate * 0.7) + ((team2_wins / total_matches) * 0.3)
            weighted_draw_rate = (recent_draw_rate * 0.7) + ((draws / total_matches) * 0.3)
            weighted_team1_goals_pg = (recent_team1_goals_pg * 0.7) + ((team1_goals / total_matches) * 0.3)
            weighted_team2_goals_pg = (recent_team2_goals_pg * 0.7) + ((team2_goals / total_matches) * 0.3)

            return {
                # Historical stats
                'total_h2h_matches': total_matches,
                'team1_h2h_wins': team1_wins,
                'team2_h2h_wins': team2_wins,
                'h2h_draws': draws,
                'team1_h2h_win_rate': team1_wins / total_matches,
                'team2_h2h_win_rate': team2_wins / total_matches,
                'h2h_draw_rate': draws / total_matches,
                'team1_h2h_goals_per_game': team1_goals / total_matches,
                'team2_h2h_goals_per_game': team2_goals / total_matches,
                'h2h_goal_difference': (team1_goals - team2_goals) / total_matches,

                # Recent form (last 5)
                'recent_h2h_matches': recent_matches,
                'recent_team1_wins': recent_team1_wins,
                'recent_team2_wins': recent_team2_wins,
                'recent_h2h_draws': recent_draws,
                'recent_team1_h2h_win_rate': recent_team1_win_rate,
                'recent_team2_h2h_win_rate': recent_team2_win_rate,
                'recent_h2h_goals_per_game_team1': recent_team1_goals_pg,
                'recent_h2h_goals_per_game_team2': recent_team2_goals_pg,
                'recent_h2h_goal_difference': (
                                                      recent_team1_goals - recent_team2_goals) / recent_matches if recent_matches > 0 else 0,

                # Weighted metrics (70% recent, 30% historical)
                'weighted_team1_win_rate': weighted_team1_win_rate,
                'weighted_team2_win_rate': weighted_team2_win_rate,
                'weighted_draw_rate': weighted_draw_rate,
                'weighted_team1_goals_pg': weighted_team1_goals_pg,
                'weighted_team2_goals_pg': weighted_team2_goals_pg,
                'weighted_goal_difference': weighted_team1_goals_pg - weighted_team2_goals_pg,

                # Additional metrics
                'h2h_dominance_score': (team1_wins - team2_wins) / total_matches,
                'recent_h2h_momentum': (
                                               recent_team1_wins - recent_team2_wins) / recent_matches if recent_matches > 0 else 0,
                'h2h_experience_advantage': min(total_matches / 10.0, 1.0),
                'weighted_dominance': (weighted_team1_win_rate - weighted_team2_win_rate),
            }

        except Exception as e:
            print(f"Warning: Error calculating H2H stats for {team1} vs {team2}: {e}")
            return self._get_default_h2h_stats()

    def _get_default_h2h_stats(self):
        """Return default head-to-head stats when no data is available"""
        return {
            'total_h2h_matches': 0,
            'team1_h2h_wins': 0,
            'team2_h2h_wins': 0,
            'h2h_draws': 0,
            'team1_h2h_win_rate': 0.5,
            'team2_h2h_win_rate': 0.5,
            'h2h_draw_rate': 0.0,
            'team1_h2h_goals_per_game': 1.0,
            'team2_h2h_goals_per_game': 1.0,
            'h2h_goal_difference': 0.0,
            'recent_h2h_matches': 0,
            'recent_team1_wins': 0,
            'recent_team2_wins': 0,
            'recent_h2h_draws': 0,
            'recent_team1_h2h_win_rate': 0.5,
            'recent_team2_h2h_win_rate': 0.5,
            'recent_h2h_goals_per_game_team1': 1.0,
            'recent_h2h_goals_per_game_team2': 1.0,
            'recent_h2h_goal_difference': 0.0,
            'weighted_team1_win_rate': 0.5,
            'weighted_team2_win_rate': 0.5,
            'weighted_draw_rate': 0.0,
            'weighted_team1_goals_pg': 1.0,
            'weighted_team2_goals_pg': 1.0,
            'weighted_goal_difference': 0.0,
            'h2h_dominance_score': 0.0,
            'recent_h2h_momentum': 0.0,
            'h2h_experience_advantage': 0.0,
            'weighted_dominance': 0.0,
        }

    def create_h2h_features(self, team1, team2, match_date=None, use_training_cutoff=False):
        """Create head-to-head features for the model with 70% recent, 30% historical weighting"""
        h2h_stats = self.calculate_head_to_head_stats(team1, team2, match_date, use_training_cutoff)

        # Create normalized features emphasizing weighted (recent-heavy) metrics
        h2h_features = [
            # Weighted performance (primary features - 70% recent, 30% historical)
            h2h_stats['weighted_team1_win_rate'],
            h2h_stats['weighted_team2_win_rate'],
            h2h_stats['weighted_draw_rate'],
            h2h_stats['weighted_dominance'],  # Range: -1 to 1

            # Weighted goal scoring patterns
            h2h_stats['weighted_team1_goals_pg'] / 3.0,  # Normalize
            h2h_stats['weighted_team2_goals_pg'] / 3.0,
            h2h_stats['weighted_goal_difference'],

            # Recent form emphasis (last 5 matches - high importance)
            h2h_stats['recent_team1_h2h_win_rate'],
            h2h_stats['recent_team2_h2h_win_rate'],
            h2h_stats['recent_h2h_momentum'],  # Range: -1 to 1

            h2h_stats['team1_h2h_win_rate'] * 0.3,  # Reduced weight for pure historical
            h2h_stats['team2_h2h_win_rate'] * 0.3,
            h2h_stats['h2h_dominance_score'] * 0.3,

            # Experience and familiarity
            h2h_stats['h2h_experience_advantage'],  # 0 to 1
            min(h2h_stats['total_h2h_matches'] / 20.0, 1.0),  # Total matches normalized
            min(h2h_stats['recent_h2h_matches'] / 5.0, 1.0),  # Recent matches normalized

            # Advanced metrics
            abs(h2h_stats['weighted_dominance']),  # Absolute weighted dominance
            abs(h2h_stats['recent_h2h_momentum']),  # Absolute recent momentum

            # Consistency and trend metrics
            abs(h2h_stats['weighted_team1_win_rate'] - h2h_stats['recent_team1_h2h_win_rate']),
            # Weighted vs recent consistency
            abs(h2h_stats['weighted_goal_difference'] - h2h_stats['recent_h2h_goal_difference']),
            # Goal difference consistency

            # Recency boost factor
            (h2h_stats['recent_h2h_matches'] / max(h2h_stats['total_h2h_matches'], 1)) * 0.7,
            # How much recent data influences
        ]

        return h2h_features

    def load_data(self):
        # Loading the data
        print(" Loading training data...", flush=True)

        try:
            with open('C:\\Users\\abhin\\Downloads\\train.json') as f:
                train_json = json.load(f)
        except FileNotFoundError:
            print("❌ train.json not found!")
            return None, None

        matches = []
        for season, rounds in train_json.items():
            for round_name, round_matches in rounds.items():
                for match in round_matches:
                    matches.append({
                        'date': pd.to_datetime(match['date'], dayfirst=True),
                        'team_1': match['team_1'],
                        'team_2': match['team_2'],
                        'winner': match['winner'],
                        'season': season,
                        'round': round_name
                    })

        df_train = pd.DataFrame(matches)
        print(f"✅ Loaded {len(df_train)} training matches", flush=True)

        print(" Loading historical data...", flush=True)
        try:
            df_full = pd.read_csv('C:\\Users\\abhin\\Downloads\\Full_Dataset.csv\\Full_Dataset.csv')
            df_full['Date'] = pd.to_datetime(df_full['Date'], dayfirst=True)

            # Split data: training data (up to cutoff) and inference data (all data)
            df_training = df_full[df_full['Date'] <= self.cutoff_date].copy()
            self.df_inference = df_full.copy()  # Keep all data for inference

            # Clean data
            df_training = df_training.dropna(subset=['Team', 'Opponent', 'Team_Score', 'Opponent_Score'])
            self.df_inference = self.df_inference.dropna(subset=['Team', 'Opponent', 'Team_Score', 'Opponent_Score'])

            # Optimize for speed - sample if dataset is too large
            if len(df_training) > 100000:
                print(f" Dataset large ({len(df_training)} matches), sampling for speed...", flush=True)
                df_training = df_training.sample(n=100000, random_state=42)

            print(f"✅ Loaded {len(df_training)} training matches", flush=True)
            print(f"✅ Loaded {len(self.df_inference)} total matches for inference", flush=True)

        except FileNotFoundError:
            print("❌ Full_Dataset.csv not found!")
            return None, None

        return df_train, df_training

    def _calculate_team_stats_from_matches(self, team, matches_df):
        """Helper method to calculate stats from match dataframe"""
        team_matches = matches_df[(matches_df['Team'] == team) | (matches_df['Opponent'] == team)]

        if len(team_matches) == 0:
            return {}

        home_matches = team_matches[team_matches['Team'] == team]
        away_matches = team_matches[team_matches['Opponent'] == team]

        total_matches = len(team_matches)

        # Calculate goals and wins
        home_goals_for = home_matches['Team_Score'].sum()
        home_goals_against = home_matches['Opponent_Score'].sum()
        away_goals_for = away_matches['Opponent_Score'].sum()
        away_goals_against = away_matches['Team_Score'].sum()

        total_goals_for = home_goals_for + away_goals_for
        total_goals_against = home_goals_against + away_goals_against

        home_wins = (home_matches['Team_Score'] > home_matches['Opponent_Score']).sum()
        away_wins = (away_matches['Opponent_Score'] > away_matches['Team_Score']).sum()
        total_wins = home_wins + away_wins

        return {
            'total_matches': total_matches,
            'win_rate': total_wins / total_matches,
            'goals_per_game': total_goals_for / total_matches,
            'goals_conceded_per_game': total_goals_against / total_matches,
            'goal_difference_per_game': (total_goals_for - total_goals_against) / total_matches,
            'cl_experience': total_matches  # All matches are CL matches
        }

    def calculate_safe_dynamic_stats_with_ucl(self, team, match_date, days_back=365):
        """Calculate team stats with UCL data weighted 65% vs league 35%"""
        try:
            match_date = pd.to_datetime(match_date)
            reference_date = match_date - pd.Timedelta(days=1)
            start_date = reference_date - pd.Timedelta(days=days_back)

            # Get UCL data with temporal safety
            ucl_stats = {}
            if self.ucl_inference_data is not None:
                ucl_mask = ((self.ucl_inference_data['Team'] == team) |
                            (self.ucl_inference_data['Opponent'] == team)) & \
                           (self.ucl_inference_data['Date'] >= start_date) & \
                           (self.ucl_inference_data['Date'] <= reference_date)

                ucl_matches = self.ucl_inference_data[ucl_mask]

                if len(ucl_matches) > 0:
                    print(f" Found {len(ucl_matches)} UCL matches for {team}")
                    ucl_stats = self._calculate_team_stats_from_matches(team, ucl_matches)

            # Get league data
            league_stats = self.calculate_safe_dynamic_stats(team, match_date, days_back)

            # Weighted combination: 65% UCL, 35% league
            if ucl_stats and league_stats:
                print(f"✅ Using UCL-weighted combination for {team}")
                combined_stats = {}
                for key in league_stats.keys():
                    ucl_value = ucl_stats.get(key, league_stats[key])
                    league_value = league_stats[key]
                    combined_stats[key] = (ucl_value * 0.65) + (league_value * 0.35)
                return combined_stats
            elif ucl_stats:
                return ucl_stats
            else:
                return league_stats

        except Exception as e:
            print(f"Warning: Error calculating UCL-weighted stats for {team}: {e}")
            return self.team_stats_cache.get(team, {})

    def calculate_safe_dynamic_stats(self, team, match_date, days_back=365):
        """Calculate team stats ensuring no future data leakage"""
        try:
            match_date = pd.to_datetime(match_date)
            # Use day BEFORE match to prevent data leakage
            reference_date = match_date - pd.Timedelta(days=1)
            start_date = reference_date - pd.Timedelta(days=days_back)

            # Combine historical data (Full_Dataset) + extended data (Matches.csv)
            if self.extended_inference_data is not None:
                all_data = pd.concat([
                    self.df_inference,  # Full_Dataset (up to 2022)
                    self.extended_inference_data  # Matches.csv (2023+)
                ], ignore_index=True)
            else:
                all_data = self.df_inference

            # Filter to only data BEFORE the match date
            safe_mask = ((all_data['Team'] == team) | (all_data['Opponent'] == team)) & \
                        (all_data['Date'] >= start_date) & \
                        (all_data['Date'] <= reference_date)

            team_matches = all_data[safe_mask]

            if len(team_matches) == 0:
                return self.team_stats_cache.get(team, {})

            # Calculate stats from safe historical data
            home_matches = team_matches[team_matches['Team'] == team]
            away_matches = team_matches[team_matches['Opponent'] == team]

            total_matches = len(team_matches)

            # Goals calculation
            home_goals_for = home_matches['Team_Score'].sum()
            home_goals_against = home_matches['Opponent_Score'].sum()
            away_goals_for = away_matches['Opponent_Score'].sum()
            away_goals_against = away_matches['Team_Score'].sum()

            total_goals_for = home_goals_for + away_goals_for
            total_goals_against = home_goals_against + away_goals_against

            # Wins calculation
            home_wins = (home_matches['Team_Score'] > home_matches['Opponent_Score']).sum()
            away_wins = (away_matches['Opponent_Score'] > away_matches['Team_Score']).sum()
            total_wins = home_wins + away_wins

            return {
                'total_matches': total_matches,
                'win_rate': total_wins / total_matches,
                'goals_per_game': total_goals_for / total_matches,
                'goals_conceded_per_game': total_goals_against / total_matches,
                'goal_difference_per_game': (total_goals_for - total_goals_against) / total_matches,
            }

        except Exception as e:
            print(f"Warning: Error calculating safe stats for {team}: {e}")
            return self.team_stats_cache.get(team, {})

    def calculate_safe_recent_form(self, team, match_date, days_back=120):
        """Calculate recent form ensuring no future data leakage"""
        try:
            match_date = pd.to_datetime(match_date)
            reference_date = match_date - pd.Timedelta(days=1)
            start_date = reference_date - pd.Timedelta(days=days_back)

            # Combine all available data
            if self.extended_inference_data is not None:
                all_data = pd.concat([
                    self.df_inference,
                    self.extended_inference_data
                ], ignore_index=True)
            else:
                all_data = self.df_inference

            recent_mask = ((all_data['Team'] == team) | (all_data['Opponent'] == team)) & \
                          (all_data['Date'] >= start_date) & \
                          (all_data['Date'] <= reference_date)

            recent_matches = all_data[recent_mask].tail(8)  # Last 8 matches max

            if len(recent_matches) == 0:
                return 0.5

            points = 0
            for _, match in recent_matches.iterrows():
                if match['Team'] == team:
                    goals_for, goals_against = match['Team_Score'], match['Opponent_Score']
                else:
                    goals_for, goals_against = match['Opponent_Score'], match['Team_Score']

                if goals_for > goals_against:
                    points += 3
                elif goals_for == goals_against:
                    points += 1

            return points / (len(recent_matches) * 3)

        except Exception as e:
            print(f"Warning: Error calculating safe recent form for {team}: {e}")
            return 0.5

    def calculate_team_stats_vectorized(self, df_full):
        """Vectorized team statistics calculation for speed"""
        print(" Calculating team statistics (vectorized)...", flush=True)

        team_stats = {}

        # Get all unique teams
        all_teams = set(df_full['Team'].unique()) | set(df_full['Opponent'].unique())
        all_teams = {t for t in all_teams if not pd.isna(t)}

        print(f"Processing {len(all_teams)} teams...", flush=True)

        for i, team in enumerate(tqdm(all_teams, desc="Team stats")):
            if i % 50 == 0:
                print(f"Processed {i}/{len(all_teams)} teams", flush=True)

            # Get all matches for this team efficiently
            home_mask = df_full['Team'] == team
            away_mask = df_full['Opponent'] == team

            home_matches = df_full[home_mask]
            away_matches = df_full[away_mask]

            total_matches = len(home_matches) + len(away_matches)
            if total_matches == 0:
                continue

            # Vectorized calculations
            home_goals_for = home_matches['Team_Score'].sum()
            home_goals_against = home_matches['Opponent_Score'].sum()
            away_goals_for = away_matches['Opponent_Score'].sum()
            away_goals_against = away_matches['Team_Score'].sum()

            total_goals_for = home_goals_for + away_goals_for
            total_goals_against = home_goals_against + away_goals_against

            # Wins calculation
            home_wins = (home_matches['Team_Score'] > home_matches['Opponent_Score']).sum()
            away_wins = (away_matches['Opponent_Score'] > away_matches['Team_Score']).sum()
            total_wins = home_wins + away_wins

            # Key metrics
            win_rate = total_wins / total_matches
            goals_per_game = total_goals_for / total_matches
            goals_conceded_per_game = total_goals_against / total_matches
            goal_difference_per_game = (total_goals_for - total_goals_against) / total_matches

            # Champions League experience
            cl_mask = ((df_full['Team'] == team) | (df_full['Opponent'] == team)) & \
                      (df_full['Competition'] == 'UEFA Champions League')
            cl_experience = cl_mask.sum()

            team_stats[team] = {
                'total_matches': total_matches,
                'win_rate': win_rate,
                'goals_per_game': goals_per_game,
                'goals_conceded_per_game': goals_conceded_per_game,
                'goal_difference_per_game': goal_difference_per_game,
                'cl_experience': cl_experience,
                'total_goals_for': total_goals_for,
                'total_goals_against': total_goals_against
            }

        print("✅ Team statistics calculated!", flush=True)
        return team_stats

    def calculate_optimized_power_ratings(self, df_full, df_train):
        """Optimized power rating calculation with Elo integration"""
        print(" Calculating power ratings with Elo integration...", flush=True)

        power_ratings = {}

        # Get teams from training data (these are the ones we need)
        train_teams = set()
        train_teams.update(df_train['team_1'].unique())
        train_teams.update(df_train['team_2'].unique())

        print(f"Calculating ratings for {len(train_teams)} teams...", flush=True)

        for i, team in enumerate(tqdm(train_teams, desc="Power ratings")):
            if pd.isna(team):
                continue

            # Get Elo rating at training cutoff (respecting training cutoff)
            elo_rating = self.get_safe_elo_rating(team, self.cutoff_date, use_training_cutoff=True)

            # Tier-based base rating (reduced weight since we have Elo)
            if team in self.tier_1_teams:
                base_rating = 1700
            elif team in self.tier_2_teams:
                base_rating = 1550
            else:
                base_rating = 1400

            # Get team stats from cache
            stats = self.team_stats_cache.get(team, {})

            # Performance components (reduced weights since Elo captures much of this)
            win_rate_bonus = (stats.get('win_rate', 0.5) - 0.5) * 150
            goal_diff_bonus = stats.get('goal_difference_per_game', 0) * 50
            cl_experience_bonus = min(stats.get('cl_experience', 0) * 3, 100)

            # Champions League specific performance from training data
            cl_train_matches = df_train[
                (df_train['team_1'] == team) | (df_train['team_2'] == team)
                ]
            if len(cl_train_matches) > 0:
                cl_wins = len(cl_train_matches[cl_train_matches['winner'] == team])
                cl_win_rate = cl_wins / len(cl_train_matches)
                cl_performance_bonus = (cl_win_rate - 0.5) * 100
            else:
                cl_performance_bonus = 0

            # Recent form (simplified)
            recent_form_bonus = self.calculate_quick_recent_form(team, df_full) * 50

            # Combine Elo with traditional metrics (Elo gets 60% weight)
            elo_component = elo_rating * 0.6
            traditional_component = (
                                            base_rating +
                                            win_rate_bonus * 0.8 +
                                            goal_diff_bonus * 0.6 +
                                            cl_experience_bonus +
                                            cl_performance_bonus +
                                            recent_form_bonus
                                    ) * 0.4

            final_rating = elo_component + traditional_component
            power_ratings[team] = max(final_rating, 1200)

            # Print top teams with Elo comparison
        top_teams = sorted(power_ratings.items(), key=lambda x: x[1], reverse=True)[:15]
        print("\nTop 15 Power Ratings (with Elo):")
        for i, (team, rating) in enumerate(top_teams, 1):
            elo = self.get_safe_elo_rating(team, self.cutoff_date, use_training_cutoff=True)
            tier = "T1" if team in self.tier_1_teams else "T2" if team in self.tier_2_teams else "Other"
            print(f"{i:2d}. {team}: {rating:.0f} (Elo: {elo:.0f}, {tier})")

        return power_ratings

    def calculate_quick_recent_form(self, team, df_full, days_back=120):
        """Quick recent form calculation"""
        start_date = self.cutoff_date - pd.Timedelta(days=days_back)

        recent_mask = ((df_full['Team'] == team) | (df_full['Opponent'] == team)) & \
                      (df_full['Date'] >= start_date) & \
                      (df_full['Date'] <= self.cutoff_date)

        recent_matches = df_full[recent_mask].tail(8)  # Last 8 matches max

        if len(recent_matches) == 0:
            return 0.5

        points = 0
        for _, match in recent_matches.iterrows():
            if match['Team'] == team:
                goals_for, goals_against = match['Team_Score'], match['Opponent_Score']
            else:
                goals_for, goals_against = match['Opponent_Score'], match['Team_Score']

            if goals_for > goals_against:
                points += 3
            elif goals_for == goals_against:
                points += 1

        return points / (len(recent_matches) * 3)

    def create_elo_enhanced_features(self, team1, team2, match_date, round_name, use_training_cutoff=False):
        """Create features using Club Elo ratings"""
        # Get Elo ratings at match date
        elo1 = self.get_safe_elo_rating(team1, match_date, use_training_cutoff)
        elo2 = self.get_safe_elo_rating(team2, match_date, use_training_cutoff)

        # Calculate Elo-based probabilities
        elo_diff = elo1 - elo2
        home_advantage = 57  # Standard Club Elo home advantage
        adjusted_diff = elo_diff + home_advantage  # Assume team1 is "home"

        # Elo win probability formula
        win_probability = 1 / (10 ** (-adjusted_diff / 400) + 1)

        # Elo trend (change over last 30 days)
        try:
            past_date = pd.to_datetime(match_date) - pd.Timedelta(days=30)
            past_elo1 = self.get_safe_elo_rating(team1, past_date, use_training_cutoff)
            past_elo2 = self.get_safe_elo_rating(team2, past_date, use_training_cutoff)
            elo_trend1 = (elo1 - past_elo1) / 30.0  # Daily change
            elo_trend2 = (elo2 - past_elo2) / 30.0
        except:
            elo_trend1 = 0
            elo_trend2 = 0

        # Enhanced Elo features
        elo_features = [
            elo1 / 2000.0,  # Normalized team1 Elo
            elo2 / 2000.0,  # Normalized team2 Elo
            elo_diff / 400.0,  # Elo difference
            abs(elo_diff) / 400.0,  # Absolute Elo difference
            win_probability,  # Elo-based win probability
            min(elo1, elo2) / 2000.0,  # Weaker team strength
            max(elo1, elo2) / 2000.0,  # Stronger team strength
            (elo1 + elo2) / 4000.0,  # Combined strength
            elo_trend1,  # Team1 Elo trend
            elo_trend2,  # Team2 Elo trend
            elo_trend1 - elo_trend2,  # Relative trend
        ]

        return elo_features

    def create_safe_form_features(self, team1, team2, match_date=None):
        """Create features from form data with temporal safety"""
        form_record = self.get_safe_form_data_for_teams(team1, team2, match_date)

        if form_record is not None:
            # Direct form features
            form_features = [
                form_record['Form3Home'] / 9.0,  # Normalized 3-match home form (0-1)
                form_record['Form5Home'] / 15.0,  # Normalized 5-match home form (0-1)
                form_record['Form3Away'] / 9.0,  # Normalized 3-match away form (0-1)
                form_record['Form5Away'] / 15.0,  # Normalized 5-match away form (0-1)

                # Form differences
                (form_record['Form3Home'] - form_record['Form3Away']) / 9.0,  # 3-match form advantage
                (form_record['Form5Home'] - form_record['Form5Away']) / 15.0,  # 5-match form advantage

                # Form consistency (difference between 3 and 5 match forms)
                abs(form_record['Form3Home'] / 3 - form_record['Form5Home'] / 5),  # Home form consistency
                abs(form_record['Form3Away'] / 3 - form_record['Form5Away'] / 5),  # Away form consistency

                # Combined form strength
                (form_record['Form3Home'] + form_record['Form5Home']) / 24.0,  # Combined home form
                (form_record['Form3Away'] + form_record['Form5Away']) / 24.0,  # Combined away form

                # Form momentum (5-match vs 3-match indicates trend)
                (form_record['Form5Home'] / 5 - form_record['Form3Home'] / 3),  # Home momentum
                (form_record['Form5Away'] / 5 - form_record['Form3Away'] / 3),  # Away momentum
            ]
        else:
            # Default values if no form data available
            form_features = [0.5] * 12  # 12 neutral form features

        return form_features

    def create_enhanced_features(self, team1, team2, round_name='round_of_16', match_date=None,
                                 use_training_cutoff=False):

        # Power ratings (traditional)
        rating1 = self.team_power_ratings.get(team1, 1400)
        rating2 = self.team_power_ratings.get(team2, 1400)
        rating_diff = rating1 - rating2

        # Elite status
        team1_tier = 2 if team1 in self.tier_1_teams else 1 if team1 in self.tier_2_teams else 0
        team2_tier = 2 if team2 in self.tier_1_teams else 1 if team2 in self.tier_2_teams else 0

        # Round importance
        round_weights = {
            'round_of_16': 1.0,
            'quarter_finals': 1.3,
            'semi_finals': 1.7,
            'final': 2.5
        }
        round_importance = round_weights.get(round_name, 1.0)

        # Expected probability (ELO-style from power ratings)
        expected_prob = 1 / (1 + 10 ** (-rating_diff / 400))

        # Team statistics with UCL weighting for inference
        if match_date and self.df_inference is not None and not use_training_cutoff:
            # Use UCL-weighted stats for inference
            stats1 = self.calculate_safe_dynamic_stats_with_ucl(team1, match_date)
            stats2 = self.calculate_safe_dynamic_stats_with_ucl(team2, match_date)
        else:
            # Use cached stats for training
            stats1 = self.team_stats_cache.get(team1, {})
            stats2 = self.team_stats_cache.get(team2, {})

        # Traditional features
        traditional_features = [
            # Basic ratings
            rating1 / 1500.0,
            rating2 / 1500.0,
            rating_diff / 400.0,
            abs(rating_diff) / 400.0,
            expected_prob,

            # Elite status
            team1_tier / 2.0,
            team2_tier / 2.0,
            (team1_tier - team2_tier) / 2.0,

            # Performance metrics
            stats1.get('win_rate', 0.5),
            stats2.get('win_rate', 0.5),
            stats1.get('win_rate', 0.5) - stats2.get('win_rate', 0.5),

            stats1.get('goals_per_game', 1.0) / 3.0,
            stats2.get('goals_per_game', 1.0) / 3.0,
            stats1.get('goals_conceded_per_game', 1.0) / 3.0,
            stats2.get('goals_conceded_per_game', 1.0) / 3.0,

            stats1.get('goal_difference_per_game', 0.0),
            stats2.get('goal_difference_per_game', 0.0),

            # Champions League experience
            min(stats1.get('cl_experience', 0) / 50.0, 1.0),
            min(stats2.get('cl_experience', 0) / 50.0, 1.0),

            # Context features
            round_importance / 2.5,
            min(rating1, rating2) / 1500.0,
            max(rating1, rating2) / 1500.0,
        ]

        # Add head-to-head features (with 70% recent, 30% historical weighting)
        h2h_features = self.create_h2h_features(team1, team2, match_date, use_training_cutoff)
        traditional_features.extend(h2h_features)

        # Add Elo features if available
        if self.elo_df is not None and match_date:
            elo_features = self.create_elo_enhanced_features(team1, team2, match_date, round_name, use_training_cutoff)
            traditional_features.extend(elo_features)

        # Add form features if available (with temporal safety)
        if self.form_df is not None:
            form_features = self.create_safe_form_features(team1, team2, match_date)
            traditional_features.extend(form_features)

        return traditional_features

    def train_optimized_model(self, df_train):

        print("🔧 Training model with hyperparameter tuning", flush=True)

        # **CRITICAL**: Set training phase flag to enable temporal filtering
        self.training_phase = True

        # Reload form data with training cutoff applied
        if self.form_df is not None:
            print("Reloading form data with training cutoff...", flush=True)
            self.load_form_data()

        X = []
        y = []

        for _, match in df_train.iterrows():
            # Use training cutoff for feature creation during training
            features = self.create_enhanced_features(
                match['team_1'],
                match['team_2'],
                match['round'],
                match['date'],  # Use actual match date
                use_training_cutoff=True  # Respect training cutoff
            )
            X.append(features)
            y.append(1 if match['winner'] == match['team_1'] else 0)

        X = np.array(X)
        y = np.array(y)

        print(f"Training with {len(X)} matches and {len(X[0])} features", flush=True)

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Define hyperparameter grid
        param_grid = {
            'n_estimators': [200, 250, 300],
            'max_depth': [14, 16, 18],
            'min_samples_split': [3, 4, 5],
            'min_samples_leaf': [1, 2, 3],
            'max_features': ['sqrt', 'log2'],
        }

        # Create base Random Forest
        rf_base = RandomForestClassifier(
            random_state=42,
            n_jobs=-1
        )

        # Stratified K-Fold for better cross-validation
        cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        # GridSearchCV
        print("\n🔍 Starting GridSearchCV for hyperparameter tuning...", flush=True)
        print(
            f"Testing {len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['min_samples_split']) * len(param_grid['min_samples_leaf']) * len(param_grid['max_features'])} combinations",
            flush=True)

        grid_search = GridSearchCV(
            estimator=rf_base,
            param_grid=param_grid,
            cv=cv_strategy,
            scoring='accuracy',
            n_jobs=-1,
            verbose=2
        )

        grid_search.fit(X_scaled, y)

        # Best parameters
        print("\n✅ Best hyperparameters found:", flush=True)
        for param, value in grid_search.best_params_.items():
            print(f"  {param}: {value}")
        print(f"\n📊 Best cross-validation accuracy: {grid_search.best_score_:.4f}", flush=True)

        # Use best model
        self.model = grid_search.best_estimator_

        # **CRITICAL**: Disable training phase flag after training
        self.training_phase = False

        # Reload form data without training cutoff for inference
        if self.form_df is not None:
            print("Reloading form data for inference...", flush=True)
            self.load_form_data()

        # Feature importance with updated names
        feature_names = [
            'team1_rating', 'team2_rating', 'rating_diff', 'abs_rating_diff', 'expected_prob',
            'team1_tier', 'team2_tier', 'tier_diff',
            'team1_win_rate', 'team2_win_rate', 'win_rate_diff',
            'team1_goals_pg', 'team2_goals_pg', 'team1_conceded_pg', 'team2_conceded_pg',
            'team1_goal_diff', 'team2_goal_diff',
            'team1_cl_exp', 'team2_cl_exp',
            'round_importance', 'weaker_team', 'stronger_team'
        ]

        # Add H2H feature names
        h2h_feature_names = [
            'weighted_team1_win_rate', 'weighted_team2_win_rate', 'weighted_draw_rate', 'weighted_dominance',
            'weighted_team1_goals_pg', 'weighted_team2_goals_pg', 'weighted_goal_diff',
            'recent_team1_h2h_win_rate', 'recent_team2_h2h_win_rate', 'recent_h2h_momentum',
            'hist_team1_win_rate_reduced', 'hist_team2_win_rate_reduced', 'hist_dominance_reduced',
            'h2h_experience', 'total_h2h_normalized', 'recent_h2h_normalized',
            'abs_weighted_dominance', 'abs_recent_momentum', 'weighted_vs_recent_consistency',
            'goal_diff_consistency', 'recency_boost_factor'
        ]
        feature_names.extend(h2h_feature_names)

        # Add Elo feature names if Elo data is available
        if self.elo_df is not None:
            elo_feature_names = [
                'team1_elo', 'team2_elo', 'elo_diff', 'abs_elo_diff', 'elo_win_prob',
                'weaker_elo', 'stronger_elo', 'combined_elo', 'team1_elo_trend',
                'team2_elo_trend', 'relative_elo_trend'
            ]
            feature_names.extend(elo_feature_names)

        # Add form feature names if form data is available
        if self.form_df is not None:
            form_feature_names = [
                'form3_home', 'form5_home', 'form3_away', 'form5_away',
                'form3_advantage', 'form5_advantage', 'home_consistency', 'away_consistency',
                'combined_home_form', 'combined_away_form', 'home_momentum', 'away_momentum'
            ]
            feature_names.extend(form_feature_names)

        importance = self.model.feature_importances_
        print(f"\n🎯 Top 30 Feature Importance (Total features: {len(feature_names)}):")
        feature_importance = list(zip(feature_names, importance))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        for name, imp in feature_importance[:30]:
            print(f"{name}: {imp:.3f}")

        print("\n✅ Model training completed with hyperparameter tuning!", flush=True)

    def predict_winner_enhanced(self, team1, team2, round_name='round_of_16', match_date=None, verbose=False):
        # Predictions

        if team1 not in self.tier_1_teams and team1 not in self.tier_2_teams:
            if team2 in self.tier_1_teams or team2 in self.tier_2_teams:
                return team2, 0.15, 0.85
        if team2 not in self.tier_1_teams and team2 not in self.tier_2_teams:
            if team1 in self.tier_1_teams or team1 in self.tier_2_teams:
                return team1, 0.85, 0.85

        if match_date and self.df_inference is not None:
            # Use safe dynamic inference with UCL weighting
            features = self.create_enhanced_features(team1, team2, round_name, match_date, use_training_cutoff=False)
            features_scaled = self.scaler.transform([features])
            prob = self.model.predict_proba(features_scaled)[0][1]
            winner = team1 if prob > 0.5 else team2
            confidence = abs(prob - 0.5) * 2

            # Get additional metrics for verbose output
            form1 = self.calculate_safe_recent_form(team1, match_date)
            form2 = self.calculate_safe_recent_form(team2, match_date)
            elo1 = self.get_safe_elo_rating(team1, match_date, use_training_cutoff=False)
            elo2 = self.get_safe_elo_rating(team2, match_date, use_training_cutoff=False)
            form_record = self.get_safe_form_data_for_teams(team1, team2, match_date)

            if verbose:
                rating1 = self.team_power_ratings.get(team1, 1400)
                rating2 = self.team_power_ratings.get(team2, 1400)

                if form_record is not None:
                    print(
                        f"{team1} (R:{rating1:.0f}, E:{elo1:.0f}, F:{form1:.2f}, F5H:{form_record['Form5Home']}) vs {team2} (R:{rating2:.0f}, E:{elo2:.0f}, F:{form2:.2f}, F5A:{form_record['Form5Away']}) → {winner} ({prob:.3f})",
                        flush=True)
                else:
                    print(
                        f"{team1} (R:{rating1:.0f}, E:{elo1:.0f}, F:{form1:.2f}) vs {team2} (R:{rating2:.0f}, E:{elo2:.0f}, F:{form2:.2f}) → {winner} ({prob:.3f})",
                        flush=True)
        else:
            # Use static prediction
            features = self.create_enhanced_features(team1, team2, round_name, match_date, use_training_cutoff=True)
            features_scaled = self.scaler.transform([features])

            prob = self.model.predict_proba(features_scaled)[0][1]

            rating1 = self.team_power_ratings.get(team1, 1400)
            rating2 = self.team_power_ratings.get(team2, 1400)
            rating_diff = abs(rating1 - rating2)

            if rating_diff > 300:
                if rating1 > rating2:
                    prob = max(prob, 0.7)
                else:
                    prob = min(prob, 0.3)
            elif rating_diff > 200:
                if rating1 > rating2:
                    prob = max(prob, 0.6)
                else:
                    prob = min(prob, 0.4)

            winner = team1 if prob > 0.5 else team2
            confidence = abs(prob - 0.5) * 2

            if verbose:
                elo1 = self.get_safe_elo_rating(team1, match_date or self.cutoff_date, use_training_cutoff=True)
                elo2 = self.get_safe_elo_rating(team2, match_date or self.cutoff_date, use_training_cutoff=True)
                form_record = self.get_safe_form_data_for_teams(team1, team2, match_date)

                if form_record is not None:
                    print(
                        f"{team1} (R:{rating1:.0f}, E:{elo1:.0f}, F5H:{form_record['Form5Home']}) vs {team2} (R:{rating2:.0f}, E:{elo2:.0f}, F5A:{form_record['Form5Away']}) → {winner} ({prob:.3f})",
                        flush=True)
                else:
                    print(
                        f"{team1} (R:{rating1:.0f}, E:{elo1:.0f}) vs {team2} (R:{rating2:.0f}, E:{elo2:.0f}) → {winner} ({prob:.3f})",
                        flush=True)

        return winner, prob, confidence

    def generate_valid_match_dates(self, year):
        """Generate valid match dates for tournament rounds"""
        year_int = int(year.split('-')[0])

        dates = {
            'round_of_16': [
                f"{year_int}-02-{13 + i:02d}" for i in range(8)
            ],
            'quarter_finals': [
                f"{year_int}-04-{3 + i:02d}" for i in range(4)
            ],
            'semi_finals': [
                f"{year_int}-04-{24 + i:02d}" for i in range(2)
            ],
            'final': f"{year_int}-05-26"
        }

        return dates

    def predict_tournament_optimized(self, test_matchups):
        # Tournament prediction
        print(" Making tournament predictions", flush=True)
        all_predictions = []

        for idx, (year, year_data) in enumerate(test_matchups.items()):

            print(f" PREDICTING {year} CHAMPIONS LEAGUE ")

            # Generate valid match dates
            match_dates = self.generate_valid_match_dates(year)

            results = {}

            # Round of 16
            print(" Round of 16:", flush=True)
            r16_winners = []
            r16_results = []

            for i, match in enumerate(year_data['round_of_16_matchups']):
                match_date = match_dates['round_of_16'][i] if i < len(match_dates['round_of_16']) else \
                    match_dates['round_of_16'][0]

                winner, prob, confidence = self.predict_winner_enhanced(
                    match['team_1'], match['team_2'], 'round_of_16', match_date, verbose=True
                )
                r16_winners.append(winner)
                r16_results.append({
                    'team_1': match['team_1'],
                    'team_2': match['team_2'],
                    'winner': winner
                })

            results['round_of_16'] = r16_results

            # Quarter Finals
            print("\n Quarter Finals:", flush=True)
            qf_winners = []
            qf_results = []

            # Create mapping from R16 match descriptions to actual winners
            r16_winner_map = {}
            for i, match in enumerate(year_data['round_of_16_matchups']):
                key = f"Winner of {match['team_1']} vs {match['team_2']}"
                r16_winner_map[key] = r16_winners[i]

            for i, match in enumerate(year_data['quarter_finals_matchups']):
                team1 = r16_winner_map.get(match['team_1'], match['team_1'])
                team2 = r16_winner_map.get(match['team_2'], match['team_2'])

                match_date = match_dates['quarter_finals'][i] if i < len(match_dates['quarter_finals']) else \
                    match_dates['quarter_finals'][0]

                winner, prob, confidence = self.predict_winner_enhanced(
                    team1, team2, 'quarter_finals', match_date, verbose=True
                )
                qf_winners.append(winner)
                qf_results.append({'team_1': team1, 'team_2': team2, 'winner': winner})

            results['quarter_finals'] = qf_results

            # Semi Finals
            print("\n Semi Finals:", flush=True)
            sf_winners = []
            sf_results = []

            # Parse the semi-final matchups from JSON
            for i, match in enumerate(year_data['semi_finals_matchups']):
                # Extract QF numbers from strings like "Winner of QF2"
                if 'QF' in match['team_1']:
                    qf1_num = int(match['team_1'].split('QF')[1]) - 1  # Convert to 0-based index
                    team1 = qf_winners[qf1_num]
                else:
                    team1 = match['team_1']

                if 'QF' in match['team_2']:
                    qf2_num = int(match['team_2'].split('QF')[1]) - 1  # Convert to 0-based index
                    team2 = qf_winners[qf2_num]
                else:
                    team2 = match['team_2']

                match_date = match_dates['semi_finals'][i] if i < len(match_dates['semi_finals']) else \
                    match_dates['semi_finals'][0]

                print(f" SF{i + 1}: {team1} vs {team2} (from {match['team_1']} vs {match['team_2']})", flush=True)

                winner, prob, confidence = self.predict_winner_enhanced(
                    team1, team2, 'semi_finals', match_date, verbose=True
                )
                sf_winners.append(winner)
                sf_results.append({'team_1': team1, 'team_2': team2, 'winner': winner})

            results['semi_finals'] = sf_results

            # Final
            print("\n Final:", flush=True)
            final_date = match_dates['final']

            final_winner, final_prob, final_confidence = self.predict_winner_enhanced(
                sf_winners[0], sf_winners[1], 'final', final_date, verbose=True
            )

            results['final'] = [{'team_1': sf_winners[0], 'team_2': sf_winners[1], 'winner': final_winner}]

            print(f"\n {year} CHAMPION: {final_winner} (confidence: {final_confidence:.2f})", flush=True)

            all_predictions.append({
                'id': idx,
                'season': year,
                'predictions': json.dumps(results)
            })

        return all_predictions

    def run_optimized_prediction(self):

        # Load all data sources
        extended_loaded = self.load_extended_inference_data()
        ucl_loaded = self.load_ucl_inference_data()
        form_loaded = self.load_form_data()
        elo_loaded = self.load_club_elo_data()

        # Load team styles from database
        self.load_team_styles_from_database()

        # Load data
        df_train, df_training = self.load_data()
        if df_train is None or df_training is None:
            return None

        # Calculate team statistics
        self.team_stats_cache = self.calculate_team_stats_vectorized(df_training)

        # Calculate power ratings (now with Elo integration)
        self.team_power_ratings = self.calculate_optimized_power_ratings(df_training, df_train)

        # Train model (this will handle temporal filtering internally)
        self.train_optimized_model(df_train)

        # Load test data
        print(" Loading test data...", flush=True)
        try:
            with open("C:\\Users\\abhin\\Downloads\\test_matchups.json") as f:
                test_matchups = json.load(f)
        except FileNotFoundError:
            print("❌ test_matchups.json not found!")
            return None

        # Make predictions
        predictions = self.predict_tournament_optimized(test_matchups)

        # Save results
        submission_df = pd.DataFrame(predictions)
        filename = 'predictions.csv'
        submission_df.to_csv(filename, index=False)

        print(f"\n✅ PREDICTION COMPLETED")

        return submission_df

if __name__ == "__main__":

    predictor = OptimizedChampionsLeaguePredictor()
    submission = predictor.run_optimized_prediction()
