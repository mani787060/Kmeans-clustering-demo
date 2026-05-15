# Student Segmentation: K-Means Clustering Pipeline
[![Machine Learning](https://img.shields.io/badge/Domain-Unsupervised%20Learning-blue)](https://scikit-learn.org/)
[![Engineering](https://img.shields.io/badge/Workflow-ML%20Pipelines-orange)](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html)
[![Mathematics](https://img.shields.io/badge/Metric-WCSS%20/%20Elbow-green)](https://en.wikipedia.org/wiki/K-means_clustering)

## 🏗️ Project Overview
This project implements an automated unsupervised learning workflow to segment students based on their academic and behavioral attributes. Using the **K-Means Clustering** algorithm, the system identifies hidden patterns in student data to create distinct "student personas."

The implementation utilizes **Scikit-Learn Pipelines**, ensuring that data preprocessing (scaling) and model fitting are encapsulated into a single, reproducible workflow.

---

## 🛠️ Technical Workflow

### 1. The Clustering Pipeline
Because K-Means is a distance-based algorithm (Euclidean distance), feature scaling is mandatory. This project implements a modular pipeline:
*   **Preprocessing Layer:** `StandardScaler` ensures all features have a mean of 0 and a variance of 1.
*   **Clustering Layer:** `KMeans` with a variable number of clusters to analyze grouping stability.

### 2. Optimal K-Selection (The Elbow Method)
*   **WCSS Analysis:** Calculating the Within-Cluster Sum of Squares to measure how "tight" the clusters are.
*   **Elbow Plot:** Visualizing the point of diminishing returns to mathematically justify the choice of $K$.

### 3. Multi-Dimensional Visualization
*   **2D Analysis:** Plotting primary features and tracking centroid positions.
*   **3D Projection:** Extending the analysis to three dimensions to observe cluster density and separation in a more complex feature space.

---

## 📊 Key Concepts Covered
*   **Centroid Initialization:** Understanding how clusters are formed around central points.
*   **Convergence:** Tracking how the algorithm iteratively minimizes WCSS.
*   **Inertia:** Using model inertia to validate the quality of the student segments.

---

## 💻 Tech Stack
*   **Language:** Python 3.9+
*   **Libraries:** Scikit-Learn, Pandas, NumPy, Matplotlib
*   **Dataset:** `student_clustering.csv`
*   **Environment:** Jupyter Notebook

---

## 🚀 Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/student-segmentation-kmeans-pipeline.git](https://github.com/your-username/student-segmentation-kmeans-pipeline.git)

2. **Install Dependencies:**
   ```bash
   pip install scikit-learn pandas numpy matplotlib

3. **Run the Notebook:**

   Execute `K-means-clustering-demo.ipynb` to see the automated scaling and clustering process in action.   
