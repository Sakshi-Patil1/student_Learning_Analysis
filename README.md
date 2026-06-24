# Student Learning Pattern Analysis

A Machine Learning project that analyzes student performance data using K-Means Clustering and classifies students into learning patterns such as:

- Slow Learner
- Average Learner
- Fast Learner

## Features

- Reads student performance dataset from CSV
- Performs feature scaling using StandardScaler
- Uses K-Means Clustering for grouping students
- Predicts learning pattern for new student data
- Provides personalized suggestions based on performance

## Dataset Features

The model uses the following attributes:

- weekly_self_study_hours
- attendance_percentage
- class_participation
- total_score

## Technologies Used

- Python
- Pandas
- Scikit-Learn

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Project

```bash
python student.py
```

## Example Input

```text
Enter Weekly Self Study Hours: 12
Enter Attendance Percentage: 90
Enter Class Participation: 8
Enter Total Score: 85
```

## Example Output

```text
Learning Pattern: Fast Learner

Suggestion:
Excellent performance!
Keep maintaining consistency.
```

## Project Structure

```text
project-folder/
│
├── student.py
├── student_performance.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## Author

Sakshi Patil