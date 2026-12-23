import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(
    page_title="Global Mobile Review Analysis",
    page_icon="📱",
    layout="wide"
)

# Application title
st.title("📱 Global Mobile Review Analysis")

st.write(
    "Smartphone Segmentation and Recommendation System"
)

# Load product dataset
@st.cache_data
def load_data():
    return pd.read_csv("mobile_product_segments.csv")

product_df = load_data()

# Recommendation System: Feature Preparation

recommendation_features = [
    "price_usd",
    "battery_life_rating",
    "camera_rating",
    "performance_rating",
    "design_rating",
    "display_rating"
]

# Prepare numerical features
X_recommend = product_df[recommendation_features].copy()

# Scale features
recommend_scaler = MinMaxScaler()

X_recommend_scaled = recommend_scaler.fit_transform(
    X_recommend
)

# Calculate similarity matrix
similarity_matrix = cosine_similarity(
    X_recommend_scaled
)

# Budget-aware recommendation function

def recommend_mobile_budget(model_name, max_budget, top_n=5):

    # Find selected smartphone
    matches = product_df[
        product_df["model"] == model_name
    ]

    if matches.empty:
        return pd.DataFrame()

    selected_idx = matches.index[0]

    # Create recommendation candidates
    candidates = product_df.copy()

    # Add similarity scores
    candidates["similarity_score"] = (
        similarity_matrix[selected_idx]
    )

    # Exclude selected smartphone
    candidates = candidates[
        candidates.index != selected_idx
    ]

    # Apply budget filter
    candidates = candidates[
        candidates["price_usd"] <= max_budget
    ]

    # Rank by similarity
    candidates = candidates.sort_values(
        "similarity_score",
        ascending=False
    )

    return candidates[
        [
            "brand",
            "model",
            "price_usd",
            "rating",
            "segment",
            "similarity_score"
        ]
    ].head(top_n)
    
# Load review-level dataset for EDA

@st.cache_data
def load_review_data():
    return pd.read_csv(
        "mobile_reviews_eda.csv"
    )

review_df = load_review_data()

# Application navigation

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "📈 EDA",
    "🎯 Segmentation",
    "📱 Recommendations",
    "💡 Insights"
])

# Overview Dashboard

with tab1:

    st.header("Smartphone Market Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Smartphones",
            product_df["model"].nunique()
        )

    with col2:
        st.metric(
            "Total Brands",
            product_df["brand"].nunique()
        )

    with col3:
        st.metric(
            "Average Price (USD)",
            f"${product_df['price_usd'].mean():,.2f}"
        )

    with col4:
        st.metric(
            "Market Segments",
            product_df["segment"].nunique()
        )

    st.subheader("Smartphone Product Dataset")

    st.dataframe(
        product_df,
        width="stretch"
    )
# EDA Dashboard

with tab2:

    st.header("Exploratory Data Analysis")

    st.subheader("Review Distribution by Brand")

    brand_counts = (
        review_df["brand"]
        .value_counts()
        .reset_index()
    )

    brand_counts.columns = [
        "Brand",
        "Review Count"
    ]

    fig_brand = px.bar(
        brand_counts,
        x="Brand",
        y="Review Count",
        color="Brand",
        title="Customer Reviews by Smartphone Brand"
    )

    st.plotly_chart(
        fig_brand,
        width="stretch"
    )
    # Country-wise review distribution

    st.subheader("Review Distribution by Country")

    country_counts = (
    review_df["country"]
    .value_counts()
    .reset_index()
    )

    country_counts.columns = [
    "Country",
    "Review Count"
    ]

    fig_country = px.bar(
    country_counts,
    x="Country",
    y="Review Count",
    color="Country",
    title="Customer Reviews by Country"
    )

    st.plotly_chart(
    fig_country,
    width="stretch"
    )
    
    # Top-rated smartphones

    st.subheader("Top 5 Rated Smartphones")

    top_rated = (
    product_df
    .sort_values("rating", ascending=False)
    .head(5)
    )
    fig_top_rated = px.bar(
    top_rated,
    x="rating",
    y="model",
    color="brand",
    orientation="h",
    title="Top 5 Smartphones by Average Customer Rating",
    labels={
        "rating": "Average Rating",
        "model": "Smartphone Model"
        }
    )

    fig_top_rated.update_layout(
        yaxis={
        "categoryorder": "total ascending"
        }
    )

    st.plotly_chart(
        fig_top_rated,
        width="stretch"
    )
    st.info(
    "Average smartphone ratings are relatively close, "
    "so ranking differences should be interpreted carefully."
    )
    # Price vs Overall Rating

    st.subheader("Price vs Overall Rating")

    fig_price_rating = px.scatter(
        product_df,
        x="price_usd",
        y="rating",
        color="brand",
        hover_name="model",
        title="Smartphone Price vs Average Customer Rating",
        labels={
        "price_usd": "Price (USD)",
        "rating": "Average Rating"
        }
    )

    st.plotly_chart(
        fig_price_rating,
        width="stretch"
    )
    # Pearson correlation

    correlation = product_df[
        ["price_usd", "rating"]
    ].corr().iloc[0, 1]

    st.metric(
        "Price vs Rating Correlation",
        f"{correlation:.3f}"
    )
    
    st.info(
        "Price and average customer rating show a very weak "
        "positive linear relationship. Higher-priced smartphones "
        "do not consistently receive higher ratings in this dataset."
)

# Segmentation Dashboard

with tab3:

    st.header("Smartphone Segmentation Analysis")

    st.write(
        "Smartphones are grouped into Budget, Mid-range "
        "and Premium segments using price-focused K-Means clustering."
    )
    # Segment distribution

    segment_counts = (
        product_df["segment"]
        .value_counts()
        .reset_index()
    )   

    segment_counts.columns = [
        "Segment",
        "Product Count"
    ]

    fig_segments = px.bar(
        segment_counts,
        x="Segment",
        y="Product Count",
        color="Segment",
        title="Smartphone Distribution by Segment"
    )

    st.plotly_chart(
        fig_segments,
        width="stretch"
    )
    # Average price by segment

    segment_prices = (
        product_df.groupby("segment")["price_usd"]
        .mean()
        .reset_index()
    )

    fig_segment_price = px.bar(
        segment_prices,
        x="segment",
        y="price_usd",
        color="segment",
        title="Average Smartphone Price by Segment",
        labels={
            "segment": "Segment",
            "price_usd": "Average Price (USD)"
        }
    )

    st.plotly_chart(
        fig_segment_price,
        width="stretch"
    )
    # Interactive segment selection

    st.subheader("Explore Smartphones by Segment")

    selected_segment = st.selectbox(
        "Select a Smartphone Segment",
        ["Budget", "Mid-range", "Premium"]
    )

    # Filter smartphones
    filtered_products = product_df[
        product_df["segment"] == selected_segment
    ]

    # Display selected smartphones
    st.dataframe(
        filtered_products[
            ["brand", "model", "price_usd", "rating"]
        ],
        width="stretch"
)

# Recommendation Dashboard

with tab4:

    st.header("Smartphone Recommendation System")

    st.write(
        "Select a smartphone and budget to discover "
        "similar alternatives."
    )

    selected_model = st.selectbox(
        "Select Smartphone",
        product_df["model"].tolist()
    )

    max_budget = st.number_input(
        "Maximum Budget (USD)",
        min_value=0.0,
        value=900.0,
        step=50.0
    )

    top_n = st.slider(
        "Number of Recommendations",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button("Get Recommendations"):

        recommendations = recommend_mobile_budget(
            model_name=selected_model,
            max_budget=max_budget,
            top_n=top_n
        )

        if recommendations.empty:
            st.warning(
                "No smartphones match the selected budget."
            )

        else:
            st.success(
                f"Found {len(recommendations)} recommendations."
            )

            st.dataframe(
                recommendations,
                width="stretch"
)

# Business Insights Dashboard

with tab5:

    st.header("Business Insights & Recommendations")

    st.subheader("1. Smartphone Market Segmentation")

    st.write(
        "The price-focused K-Means model identified three "
        "smartphone segments across 22 products."
    )

    segment_summary = (
        product_df.groupby("segment")
        .agg(
            product_count=("model", "count"),
            avg_price=("price_usd", "mean"),
            avg_rating=("rating", "mean")
        )
        .round(3)
    )

    st.dataframe(
        segment_summary,
        width="stretch"
    )
    st.subheader("2. Customer Satisfaction")

    highest_rated = product_df.loc[
        product_df["rating"].idxmax()
    ]

    lowest_rated = product_df.loc[
        product_df["rating"].idxmin()
    ]

    st.success(
        f"Highest-rated smartphone: "
        f"{highest_rated['brand']} {highest_rated['model']} "
        f"({highest_rated['rating']:.3f}/5)"
    )

    st.info(
        f"Lowest-rated smartphone: "
        f"{lowest_rated['brand']} {lowest_rated['model']} "
        f"({lowest_rated['rating']:.3f}/5)"
    )
    
    st.subheader("3. Price vs Customer Satisfaction")

    price_rating_corr = product_df[
        ["price_usd", "rating"]
    ].corr().iloc[0, 1]

    st.metric(
        "Pearson Correlation",
        f"{price_rating_corr:.3f}"
    )

    st.write(
        "Smartphone price has a very weak positive linear "
        "relationship with average customer ratings in this dataset."
    )
    
    st.subheader("4. Recommendation System Insights")

    st.write(
        "The similarity-based recommendation system identifies "
        "smartphones with comparable customer-rated characteristics "
        "and allows users to filter recommendations by budget."
    )

    st.info(
        "Recommendations are based on representative prices and "
        "aggregated customer ratings, not actual hardware specifications."
)