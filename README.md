Global Mobile Review Analysis & Recommendation System

Project 4 | GUVI × HCL

Project Type: Data Analytics, Unsupervised Machine Learning and Recommendation System

Technologies: Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit

1. Project Overview

The Global Mobile Review Analysis project focuses on analyzing smartphone review data to identify patterns in pricing, customer ratings and product characteristics.

The dataset contains customer reviews from different smartphone brands and countries.

The main objective is to clean and analyze the data, group similar smartphones using K-Means clustering, and develop a similarity-based recommendation system.

An interactive Streamlit application is developed to visualize the findings and recommend smartphones based on product characteristics and user budget.

The project follows an end-to-end data analytics and machine learning workflow.

2. Problem Statement

The smartphone industry generates large amounts of data related to product pricing, customer ratings, reviews and product characteristics.

However, raw data often contains missing values, inconsistent data types and information that requires preprocessing before analysis.

The challenge is to transform the raw dataset into a structured format and apply machine learning techniques to identify meaningful smartphone segments.

Additionally, customers may find it difficult to compare smartphones based on price and product characteristics.

This project addresses these challenges through:

Data preprocessing
Exploratory Data Analysis (EDA)
K-Means clustering
Product segmentation
Similarity-based recommendations
Interactive visualization using Streamlit
3. Project Objectives

The main objectives are:

Clean and preprocess the smartphone review dataset using Python.
Perform Exploratory Data Analysis to identify patterns and trends.
Select relevant numerical features for machine learning.
Apply K-Means clustering to group similar smartphones.
Analyze and interpret the resulting clusters.
Develop a similarity-based smartphone recommendation system.
Allow users to filter recommendations based on budget.
Build an interactive Streamlit application.
Generate meaningful insights to support product comparisons and decision-making.
4. Dataset Description

The original dataset contains:

Parameter	Details
Total records	50,000
Total original columns	22
Smartphone brands	7
Unique smartphone models	22
Countries	8
Dataset format	CSV
Data type	Structured customer review data
Important columns

The dataset includes:

review_id
customer_name
age
brand
model
price_usd
price_local
currency
exchange_rate_to_usd
rating
sentiment
country
language
review_date
verified_purchase
battery_life_rating
camera_rating
performance_rating
design_rating
display_rating
helpful_votes
source

The dataset contains customer-rated product characteristics rather than actual hardware specifications such as RAM, processor or battery capacity.

5. Data Preprocessing

Data preprocessing was performed using Pandas and NumPy.

5.1 Missing-value identification

Five original columns contained missing values.

Column	Missing values
price_usd	2,450
price_local	2,431
rating	2,453
sentiment	2,445
source	2,448

Missing-value patterns were investigated before selecting appropriate handling methods.

For product-level aggregation, available valid price and rating observations were used rather than automatically filling every missing value.

5.2 Duplicate records

Duplicate records were checked using:

duplicated().sum()

Result: No fully duplicated records were identified.

5.3 Data type conversion

Two columns required conversion.

Review date

The review_date column was converted from string to datetime using pd.to_datetime().

Local price

The price_local column contained currency symbols and different currency formats.

Currency symbols were removed using string operations and regular expressions.

The cleaned values were converted into numerical format using pd.to_numeric().

5.4 Feature selection

Columns such as review_id and customer_name were excluded from machine learning inputs because they do not represent meaningful smartphone characteristics.

The following numerical features were selected as clustering candidates:

Price in USD
Overall rating
Battery rating
Camera rating
Performance rating
Design rating
Display rating

After correlation analysis, the overall rating was excluded from the initial K-Means inputs to reduce overlapping information.

5.5 Product-level aggregation

The original dataset contained 50,000 review records representing 22 smartphone models.

Since the objective was smartphone product segmentation, the review-level dataset was aggregated using:

Brand + Model

Aggregation methods:

Median for representative USD price
Mean for customer ratings and product characteristics

The resulting dataset contained:

22 rows × 9 columns

The aggregated features had no missing values.

5.6 Feature scaling

StandardScaler was applied to numerical clustering features.

Standardization transforms features using:

Z=\frac{X-\mu}{\sigma}

This helps prevent differences in numerical scale from dominating K-Means distance calculations.

Categorical identifiers such as brand and model were retained for reporting rather than included in the initial clustering feature matrix.

6. Exploratory Data Analysis (EDA)

EDA was performed using Pandas, Matplotlib, Seaborn and Plotly.

6.1 Brand-wise review distribution

The dataset contains seven smartphone brands.

Review counts were relatively balanced across brands.

Xiaomi had the highest review count, while Samsung had the lowest.

Insight: Review volume does not necessarily represent customer satisfaction or actual market share.

6.2 Country-wise review distribution

Reviews were distributed across eight countries.

The USA contributed the highest number of reviews, while India contributed the lowest.

The overall distribution was relatively balanced.

6.3 Brand-country analysis

A heatmap was created to compare review counts across brands and countries.

Realme in the USA and Xiaomi in Brazil showed relatively high review counts.

The analysis helped identify geographic patterns in dataset representation.

6.4 Top-rated and low-rated smartphones

The product-level dataset was used to compare average customer ratings.

Category	Smartphone	Average rating
Highest-rated	Apple iPhone 14	3.186
Lowest-rated	Samsung Galaxy S24	3.075

The difference was approximately 0.11 rating points.

Insight: Average customer ratings were relatively similar across the smartphone models.

6.5 Price versus overall rating

A scatter plot was created to examine the relationship between smartphone price and average rating.

Pearson correlation was calculated.

Correlation coefficient: +0.093

This indicates a very weak positive linear relationship.

Insight: Higher smartphone prices do not consistently correspond to higher customer ratings in this dataset.

6.6 Feature correlation analysis

A correlation heatmap was created using the numerical product features.

The overall rating showed relatively strong positive correlations with several aspect ratings.

For example:

Overall rating and camera rating: approximately +0.87
Overall rating and battery rating: approximately +0.79

These findings helped identify potentially redundant clustering features.

7. K-Means Clustering

K-Means is an unsupervised machine learning algorithm that groups observations based on feature similarity.

It uses cluster centroids and minimizes within-cluster squared distances.

7.1 Features used

Six numerical features were selected:

price_usd
battery_life_rating
camera_rating
performance_rating
design_rating
display_rating

7.2 Selecting the number of clusters

Two evaluation methods were used.

Elbow Method

The Elbow Method examines how inertia decreases as the number of clusters increases.

Silhouette Score

Silhouette Score evaluates cluster cohesion and separation.

Higher scores generally indicate better-separated clusters.

7.3 Clustering experiments

Three feature-weighting approaches were investigated.

Experiment A: Equal individual feature weights

All six standardized features were given equal individual weights.

The resulting clusters were influenced substantially by customer-rated characteristics.

Experiment B: Balanced price and rating-group weights

The combined influence of the five aspect-rating features was reduced to balance them against price.

This improved price-oriented grouping, although some higher-priced products remained in different clusters.

Experiment C: Price-focused weighting

Greater importance was assigned to price while retaining the five aspect-rating features.

The standardized price feature was multiplied by 2, and each standardized aspect-rating feature was divided by √5.

This produced more interpretable price-oriented groups.

7.4 Final cluster selection

For Experiment C, the Silhouette Scores included:

K	Silhouette Score
2	0.4856
3	0.3960
4	0.3850
5	0.3498
6	0.3703

Although K=2 achieved the highest score, K=3 was selected because it supported the business objective of identifying three price-oriented smartphone segments.

This decision considered both statistical evaluation and business interpretability.

7.5 Final segmentation results

Segment	Products	Average price (USD)
Budget	8	$458.40
Mid-range	10	$803.03
Premium	4	$1,101.05

The segments represent relative price levels within the available dataset.

The premium segment contained the four Apple smartphones represented in the data.

Clustering conclusion

K-Means successfully grouped the 22 smartphones into three interpretable price-oriented segments.

However, differences in average customer-rated characteristics between the segments were relatively small.

Therefore, the clusters are best interpreted as price-focused product segments, rather than objectively high-performance or low-performance categories.

8. Smartphone Recommendation System

A similarity-based recommendation system was developed using structured product features.

8.1 Feature selection

Six numerical features were used:

Price
Battery rating
Camera rating
Performance rating
Design rating
Display rating
8.2 Feature scaling

MinMaxScaler was used to transform feature values into a range between 0 and 1.

This reduced the effect of differences in numerical scales.

8.3 Cosine Similarity

Cosine Similarity was used to measure similarity between smartphone feature vectors.

\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}

The system calculated a 22 × 22 similarity matrix.

8.4 Recommendation logic

The recommendation system:

Accepts a selected smartphone model.
Retrieves similarity scores.
Excludes the selected smartphone.
Applies the user's maximum budget.
Sorts eligible smartphones by similarity.
Returns the requested number of recommendations.

8.5 Comparison with Euclidean Distance

Euclidean Distance was also tested as an alternative similarity method.

Euclidean Distance measures differences in feature values, while Cosine Similarity measures vector direction.

Cosine Similarity with MinMax scaling was retained as the initial recommendation approach because it supported the project's cross-segment recommendation objective.

8.6 Recommendation validation

The recommendation system was tested using:

Apple iPhone 14
Samsung Galaxy S24
Realme Narzo 70

Different budget constraints were tested.

The system successfully:

Excluded the selected smartphone.
Respected maximum budgets.
Returned fewer recommendations when necessary.
Handled zero-budget scenarios.
Ranked eligible smartphones by similarity.

Limitation: Similarity scores represent mathematical feature similarity, not recommendation accuracy or verified customer satisfaction.

9. Streamlit Application

An interactive web application was developed using Streamlit.

The application contains five tabs.

Overview

Displays:

Total smartphone models
Total brands
Average representative price
Number of market segments
Product dataset
EDA

Includes interactive visualizations for:

Brand-wise review distribution
Country-wise review distribution
Top-rated smartphones
Price versus overall rating
Segmentation

Displays:

Smartphone counts by segment
Average price by segment
Interactive segment selection
Smartphone details within each segment
Recommendations

Allows users to:

Select a smartphone
Enter a maximum budget
Choose the number of recommendations
View similar smartphones
Compare prices, ratings, segments and similarity scores
Insights

Summarizes:

Product segmentation
Customer satisfaction
Price-rating relationships
Recommendation-system findings

10. Installation and Execution
Requirements

The application uses:

Python
Streamlit
Pandas
NumPy
Scikit-learn
Plotly
Installation

Open a terminal in the project folder.

Install dependencies:

python -m pip install -r requirements.txt

Run the application:

python -m streamlit run app.py

The application can then be accessed through the local Streamlit address, typically:

http://localhost:8501

11. Key Project Findings

The analysis produced the following findings:

The dataset contains 50,000 reviews covering 22 smartphone models.
Review distribution is relatively balanced across brands and countries.
Average smartphone ratings are closely grouped.
Price and overall customer rating have a very weak positive correlation of +0.093.
K-Means identified three price-oriented segments.
Premium-priced smartphones did not show substantially higher average customer ratings.
Cosine Similarity successfully generated cross-segment smartphone recommendations.
Budget filtering improved the practical usefulness of the recommendation interface.

12. Project Limitations

The project has several limitations.

Limited number of unique products
    Although the original dataset contains 50,000 reviews, it represents only 22 smartphone models.

Review-based characteristics
    The dataset does not include actual hardware specifications such as RAM, processor type or battery capacity.

Limited rating variation
    Average customer ratings are relatively similar across products.

Price-focused clustering
    Feature weighting was deliberately adjusted to emphasize price. Therefore, the resulting segments are influenced by the selected business objective.

Recommendation validation
    The recommendation system was evaluated through functional tests and manual inspection. Actual user feedback and recommendation relevance labels were not available.

13. Future Improvements

Possible future improvements include:

1.Adding more smartphone models.
2.Including actual hardware specifications.
3.Supporting customer-selected feature priorities.
4.Introducing minimum rating filters.
5.Comparing additional clustering algorithms.
6.Evaluating recommendation quality using user feedback.
7.Improving the application interface.
8.Deploying the Streamlit application online.

14. Conclusion

This project helped me understand the complete workflow of data analytics and unsupervised machine learning.

I learned how to preprocess raw data, select meaningful features, perform EDA, apply K-Means clustering, evaluate cluster quality and build a similarity-based recommendation system.

One of the most important learnings was that the mathematically highest-scoring clustering solution may not always be the most suitable choice for a particular business objective.

I also learned how feature scaling, feature weighting and similarity metrics influence machine learning results.

Finally, I developed an interactive Streamlit application to present the analysis and allow users to explore smartphone segments and recommendations.

The project provided practical experience in building an end-to-end data analytics and machine learning solution using Python.