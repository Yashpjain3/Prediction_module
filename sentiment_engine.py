import pandas as pd
import numpy as np
from google.cloud import bigquery
from transformers import pipeline
import os

# Suppress HuggingFace warnings for clean terminal output
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

class FinBERTSentimentEngine:
    def __init__(self, gcp_credentials_path=None):
        """
        Initializes the BigQuery client and loads the FinBERT NLP model.
        """
        if gcp_credentials_path:
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = gcp_credentials_path
            
        print("Loading FinBERT Financial NLP Model (This takes a moment)...")
        # Load the pre-trained FinBERT model for financial sentiment analysis
        self.nlp = pipeline("sentiment-analysis", model="ProsusAI/finbert")
        print("FinBERT Loaded Successfully.")

    def fetch_gdelt_headlines(self, days_back=2, limit=100):
        """
        Executes a SQL query against the public GDELT database on BigQuery to 
        extract recent financial and geopolitical news headlines.
        """
        print(f"Querying GDELT via BigQuery for the last {days_back} days of news...")
        client = bigquery.Client()

        # Querying the GDELT 2.0 Global Knowledge Graph
        # Filtering for economic, monetary, and geopolitical themes
        query = f"""
            SELECT DocumentIdentifier as url, V2Tone
            FROM `gdelt-bq.gdeltv2.gkg_partitioned`
            WHERE (_PARTITIONTIME >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL {days_back} DAY))
              AND (
                V2Themes LIKE '%ECON_INFLATION%' OR 
                V2Themes LIKE '%ECON_INTEREST_RATES%' OR
                V2Themes LIKE '%CRISISLEX_CRISISLEXREC%' OR 
                V2Themes LIKE '%WB_135_CENTRAL_BANKS%'
              )
            LIMIT {limit}
        """
        
        query_job = client.query(query)
        results = query_job.result()
        
        # GDELT stores URLs, we will extract a 'pseudo-headline' from the URL slug for the NLP to read
        # In a full production app, you would use a web scraper (like BeautifulSoup) to pull the actual article H1.
        headlines = []
        for row in results:
            url = row.url
            # Extract the slug from the URL and replace hyphens with spaces to create a readable string
            slug = url.split('/')[-1].split('.')[0].replace('-', ' ')
            if len(slug) > 20: # Filter out junk URLs
                headlines.append(slug)
                
        print(f"Extracted {len(headlines)} viable financial/geopolitical headlines.")
        return headlines

    def fetch_gdelt_headlines_by_day(self, start_date, end_date, limit_per_day=25):
        """
        Pulls GDELT headlines for the full [start_date, end_date] range in
        ONE query, grouped by day, so every historical trading day gets its
        own real headline batch (and therefore its own real sentiment score)
        instead of one scalar broadcast across the whole training set.

        Returns: dict of {pd.Timestamp(date): [headline, headline, ...]}

        NOTE: querying day-by-day (~1,500 separate BigQuery calls for a
        6-year history) would be slow and expensive -- this groups by day
        in SQL instead, one query total.
        """
        print(f"Querying GDELT via BigQuery for {start_date.date()} -> {end_date.date()}...")
        client = bigquery.Client()

        query = """
            SELECT
              DATE(_PARTITIONTIME) AS day,
              DocumentIdentifier AS url
            FROM `gdelt-bq.gdeltv2.gkg_partitioned`
            WHERE _PARTITIONTIME BETWEEN TIMESTAMP(@start_date) AND TIMESTAMP(@end_date)
              AND (
                V2Themes LIKE '%ECON_INFLATION%' OR
                V2Themes LIKE '%ECON_INTEREST_RATES%' OR
                V2Themes LIKE '%CRISISLEX_CRISISLEXREC%' OR
                V2Themes LIKE '%WB_135_CENTRAL_BANKS%'
              )
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("start_date", "DATE", start_date.date()),
                bigquery.ScalarQueryParameter("end_date", "DATE", end_date.date()),
            ]
        )
        results = client.query(query, job_config=job_config).result()

        by_day = {}
        for row in results:
            slug = row.url.split('/')[-1].split('.')[0].replace('-', ' ')
            if len(slug) > 20:
                by_day.setdefault(pd.Timestamp(row.day), []).append(slug)

        # cap headlines per day so FinBERT batches stay reasonably sized
        by_day = {d: h[:limit_per_day] for d, h in by_day.items()}
        print(f"Retrieved headlines for {len(by_day)} distinct days.")
        return by_day

    def analyze_sentiment(self, headlines):
        """
        Pipes the unstructured headlines through FinBERT and returns a
        normalized numeric tensor score (-1.0 to 1.0) plus a graduated
        geopolitical risk score (0.0 to 1.0).
        """
        if not headlines:
            return 0.0, 0.0

        print("Piping headlines through FinBERT...")
        results = self.nlp(headlines)

        # Map FinBERT's text labels to a numeric scale for the XGBoost model
        score_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}

        total_sentiment = 0
        # Weighted sum of negative-confidence, rather than a hard
        # panic_count/threshold ratio. The original formula
        # (panic_count / (len*0.3)) hits its 1.0 ceiling as soon as ~30%
        # of headlines are high-confidence negative -- easy to trip on a
        # single batch of financial-news headlines, which tend to skew
        # alarmist by nature (yfinance/GDELT headlines about rate hikes,
        # tension, selloffs read as "negative" even on an ordinary day).
        # That leaves the feature pinned at the max most of the time,
        # carrying far less information than a genuinely graduated score.
        weighted_negative = 0.0

        for res in results:
            label = res['label']
            confidence = res['score']

            numeric_score = score_map[label] * confidence
            total_sentiment += numeric_score

            if label == "negative":
                # only count confidence ABOVE a baseline as "risk-adding",
                # so a barely-negative headline doesn't count the same as
                # a strongly negative one
                weighted_negative += max(0.0, confidence - 0.5)

        avg_sentiment = total_sentiment / len(headlines)

        # Smooth, graduated risk score: scales continuously with how much
        # high-confidence negative content is present, saturating only
        # as headlines approach uniformly strong negative sentiment,
        # rather than tripping to 1.0 on a modest negative skew.
        geopolitical_risk = np.tanh(weighted_negative / (len(headlines) * 0.5))

        return avg_sentiment, float(geopolitical_risk)

if __name__ == "__main__":
    # --- Sandbox Testing ---
    # You must have a Google Cloud Service Account JSON file downloaded to test the BigQuery live extraction.
    # For now, we will test the FinBERT brain directly on a few hardcoded headlines.
    
    engine = FinBERTSentimentEngine()
    
    test_headlines = [
        "Federal Reserve signals aggressive tapering and massive interest rate hikes",
        "Middle east tensions escalate violently overnight causing massive supply chain disruptions",
        "US Dollar weakens as inflation data comes in cooler than expected",
        "Gold imports in India surge ahead of Diwali festival",
        "Central banks remain cautious on economic outlook"
    ]
    
    print("\n--- Testing FinBERT on Sample Headlines ---")
    for headline in test_headlines:
        res = engine.nlp(headline)[0]
        print(f"Headline: '{headline}'")
        print(f"-> FinBERT Read: {res['label'].upper()} (Confidence: {res['score']:.2f})\n")
        
    avg_sent, geo_risk = engine.analyze_sentiment(test_headlines)
    print(f"Final Aggregated News Sentiment Score: {avg_sent:.4f} (Fed to Model as 'news_sentiment')")
    print(f"Final Geopolitical Risk Score: {geo_risk:.4f} (Fed to Model as 'geopolitical_risk')")