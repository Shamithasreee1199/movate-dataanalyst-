# ✅ Full Python Script: BestBuy Review Scraper with Sentiment, Clustering, Issue Labeling + Analysis + Suggestions

from playwright.sync_api import sync_playwright
import pandas as pd
import os
import time
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import logging
import sys
from urllib.parse import urlparse, parse_qs, urlencode
import matplotlib.pyplot as plt
import openai

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.info

def clean_text(text):
    return text.replace("\n", " ").replace("\r", "").strip() if text else ""

def map_sentiment(rating):
    try:
        r = float(rating)
        return "Negative" if r <= 2 else "Neutral" if r == 3 else "Positive"
    except:
        return "Unknown"

def generate_clusters(df, num_clusters=20):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(df["Review"].tolist(), show_progress_bar=True)
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    df["Cluster"] = kmeans.fit_predict(embeddings)
    return df

def extract_cluster_issues(df, cluster_col="Cluster", text_col="Review"):
    openai.api_key = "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"  # Replace with your real API key
    cluster_names = {}
    for cluster_id in sorted(df[cluster_col].unique()):
        cluster_reviews = df[df[cluster_col] == cluster_id][text_col].tolist()
        if not cluster_reviews:
            cluster_names[cluster_id] = {"name": f"Issue Cluster {cluster_id}", "suggestion": "Needs manual review"}
            continue

        prompt = f"""
        These customer reviews describe a shared problem with a product.
        Your task is to:
        1. Name the issue in a general way (e.g., 'Battery problem', 'Connectivity issue')
        2. Suggest what the company can do to fix the problem

        Reviews:
        {chr(10).join(cluster_reviews[:10])}

        Respond in this format:
        Cluster Name: <short issue name>
        Suggestion: <solution>
        """

        try:
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}]
            )
            reply = response.choices[0].message.content
            lines = reply.splitlines()
            name_line = next((l for l in lines if l.lower().startswith("cluster name")), "")
            suggestion_line = next((l for l in lines if l.lower().startswith("suggestion")), "")

            cluster_name = name_line.split(":", 1)[1].strip() if ":" in name_line else f"Cluster {cluster_id}"
            suggestion = suggestion_line.split(":", 1)[1].strip() if ":" in suggestion_line else "No suggestion"

            cluster_names[cluster_id] = {"name": cluster_name, "suggestion": suggestion}

        except Exception as e:
            cluster_names[cluster_id] = {"name": f"Issue Cluster {cluster_id}", "suggestion": "OpenAI call failed"}

    df["Cluster Name"] = df[cluster_col].map(lambda c: cluster_names[c]["name"])
    return df, cluster_names

def create_sentiment_pie_chart(df, output_dir, product_id):
    sentiment_counts = df['Sentiment'].value_counts()
    plt.figure(figsize=(6, 6))
    plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%', colors=['#f54242','#f5a742','#42f554'])
    plt.title(f"Sentiment Distribution for {product_id}")
    plt.savefig(os.path.join(output_dir, f"{product_id}_sentiment_pie_chart.png"))
    plt.close()

def create_pareto_chart(df, output_dir, product_id):
    counts = df['Cluster Name'].value_counts()
    sorted_counts = counts.sort_values(ascending=False)
    cum_perc = sorted_counts.cumsum() / sorted_counts.sum() * 100
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.bar(sorted_counts.index, sorted_counts.values, color='skyblue')
    ax1.set_ylabel('Counts')
    ax1.set_xticklabels(sorted_counts.index, rotation=45, ha='right')
    ax2 = ax1.twinx()
    ax2.plot(sorted_counts.index, cum_perc, color='red', marker='o', linestyle='-')
    ax2.set_ylabel('Cumulative %')
    plt.title(f"Pareto Analysis for {product_id}")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{product_id}_pareto_chart.png"))
    plt.close()

def generate_suggestions(cluster_names):
    suggestions = []
    for values in cluster_names.values():
        suggestions.append({"Issue": values["name"], "Suggestion": values["suggestion"]})
    return pd.DataFrame(suggestions)

def scrape_bestbuy_reviews(url, max_pages=20):
    output_dir = str(Path.home() / "Downloads")
    reviews = []
    parsed = urlparse(url)
    query_params = parse_qs(parsed.query)
    query_params.pop("page", None)
    base_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    query = urlencode(query_params, doseq=True)
    product_id = parsed.path.split("/")[-1]
    os.makedirs(output_dir, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent="Mozilla/5.0",
            viewport={"width": 1280, "height": 800},
            java_script_enabled=True
        )

        for page_num in range(1, max_pages + 1):
            full_url = f"{base_url}?{query}&page={page_num}" if query else f"{base_url}?page={page_num}"
            log(f"\n🔄 Scraping page {page_num} for: {product_id}")
            try:
                page = context.new_page()
                page.goto(full_url, wait_until="domcontentloaded", timeout=90000)
                page.wait_for_selector("li.review-item", timeout=20000)
            except Exception as e:
                log(f"⚠️ Failed page {page_num}: {e}")
                continue

            review_items = page.query_selector_all("li.review-item")
            if not review_items:
                log("✅ No more reviews found.")
                page.close()
                break

            for item in review_items:
                def extract(selector):
                    try:
                        return clean_text(item.query_selector(selector).inner_text())
                    except:
                        return ""
                def extract_rating():
                    try:
                        rating_el = item.query_selector("p.visually-hidden")
                        text = rating_el.inner_text().strip()
                        return text.replace("Rated ", "").replace(" out of 5 stars", "").strip()
                    except:
                        return ""
                body = extract(".pre-white-space")
                rating = extract_rating()
                sentiment = map_sentiment(rating)
                reviews.append({
                    "Reviewer": extract(".ugc-author"),
                    "Title": extract(".review-title"),
                    "Review": body,
                    "Rating": rating,
                    "Sentiment": sentiment,
                    "Helpfulness": extract(".feedback-display .helpfulness-button"),
                    "Recommendation": extract(".ugc-recommendation")
                })
            page.close()
            time.sleep(2)
        browser.close()

    if not reviews:
        log("⚠️ No reviews found.")
        return

    df = pd.DataFrame(reviews)
    df = df.dropna(subset=["Review"]).reset_index(drop=True)

    create_sentiment_pie_chart(df, output_dir, product_id)

    # Filter for 1–3 star ratings only for clustering
    df_filtered = df[df['Sentiment'].isin(['Negative', 'Neutral'])].copy()
    df_filtered = df_filtered.reset_index(drop=True)
    df_filtered = generate_clusters(df_filtered, num_clusters=20)
    df_filtered, cluster_names = extract_cluster_issues(df_filtered)

    create_pareto_chart(df_filtered, output_dir, product_id)

    df_filtered.to_excel(os.path.join(output_dir, f"{product_id}_1to3stars_clusters.xlsx"), index=False)
    df.to_excel(os.path.join(output_dir, f"{product_id}_all_reviews.xlsx"), index=False)

    suggestion_df = generate_suggestions(cluster_names)
    suggestion_df.to_excel(os.path.join(output_dir, f"{product_id}_cluster_suggestions.xlsx"), index=False)

    log(f"✅ Analysis completed. Files saved to {output_dir}")

if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else input("🔗 Enter BestBuy product reviews URL: ").strip()
    scrape_bestbuy_reviews(url, max_pages=20)
