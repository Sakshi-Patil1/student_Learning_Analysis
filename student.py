import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ==========================
# LOAD DATASET
# ==========================

students = pd.read_csv("student_performance.csv")

# ==========================
# SELECT FEATURES
# ==========================

features = [
    "weekly_self_study_hours",
    "attendance_percentage",
    "class_participation",
    "total_score"
]

X = students[features]

# ==========================
# SCALE DATA
# ==========================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# ==========================
# K-MEANS CLUSTERING
# ==========================

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

students["Cluster"] = kmeans.fit_predict(X_scaled)

# ==========================
# CLUSTER ANALYSIS
# ==========================

cluster_summary = students.groupby("Cluster")[features].mean()

print("\nCluster Summary:\n")
print(cluster_summary)

# ==========================
# ASSIGN LABELS
# ==========================

sorted_clusters = (
    cluster_summary["total_score"]
    .sort_values()
    .index
    .tolist()
)

cluster_labels = {
    sorted_clusters[0]: "Slow Learner",
    sorted_clusters[1]: "Average Learner",
    sorted_clusters[2]: "Fast Learner"
}

students["LearningPattern"] = (
    students["Cluster"]
    .map(cluster_labels)
)

# ==========================
# USER INPUT
# ==========================

print("\n==============================")
print("STUDENT LEARNING PATTERN ANALYSIS")
print("==============================")

study_hours = float(
    input("Enter Weekly Self Study Hours: ")
)

attendance = float(
    input("Enter Attendance Percentage: ")
)

participation = float(
    input("Enter Class Participation: ")
)

score = float(
    input("Enter Total Score: ")
)

# ==========================
# PREPARE USER DATA
# ==========================

user_data = pd.DataFrame(
    [[
        study_hours,
        attendance,
        participation,
        score
    ]],
    columns=features
)

user_scaled = scaler.transform(user_data)

# ==========================
# PREDICT CLUSTER
# ==========================

predicted_cluster = kmeans.predict(user_scaled)[0]

learning_pattern = cluster_labels[
    predicted_cluster
]

# ==========================
# DISPLAY RESULT
# ==========================

print("\n==============================")
print("RESULT")
print("==============================")

print(
    f"\nLearning Pattern: "
    f"{learning_pattern}"
)

# ==========================
# PERSONALIZED SUGGESTION
# ==========================

if learning_pattern == "Fast Learner":

    print(
        "\nSuggestion:"
        "\nExcellent performance!"
        "\nKeep maintaining consistency."
    )

elif learning_pattern == "Average Learner":

    print(
        "\nSuggestion:"
        "\nYou are doing well."
        "\nTry increasing study hours and participation."
    )

else:

    print(
        "\nSuggestion:"
        "\nFocus on regular study habits."
        "\nImprove attendance and participation."
    )

print("\n==============================")