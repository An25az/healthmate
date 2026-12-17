# HealthMate: Fitness and Wellness Android App (Kotlin + Firebase)

HealthMate is an Android app for tracking daily health goals: activity, meals, sleep, water and body metrics. It's written in **Kotlin** with **Firebase Authentication** and the **Firebase Realtime Database**, across about 30 screens.

**Team project** by Muhammad Anas, Ali Khan and Haider Rizvi.

## Features

- **Onboarding and accounts:** get-started flow, sign up and log in with email and password (Firebase Auth), and profile completion (height, weight, BMI)
- **Home dashboard:** heart rate, calories, sleep and today's targets at a glance
- **Daily targets:** set goals for water, calories, steps, workout time, sleep and meals. They're stored per user in the Realtime Database (`UserTargets`).
- **Activity tracker:** log activities, see activity progress and the latest activity feed (`Latest Activities`)
- **Meal planner:** breakfast, lunch and dinner schedule, "find something to eat" categories and diet recommendations
- **Sleep tracker:** sleep schedule, ideal bedtime and last night's sleep
- **Profile:** edit details, change the photo (camera capture) and a notifications screen

## Repository layout

```
android/
  kotlin/      Activities and data classes (UserProfile, TargetData), package com.alikhan.healthmate
  layouts/     XML layouts for each screen
  drawables/   App images and icons
health-risk-predictor/
  health_risk_predictor.py   Experimental ML companion script (see below)
```

These are the app's source files, not a complete Android Studio project, so there are no Gradle files and no `google-services.json`. To build it, create an empty Kotlin project with the package `com.alikhan.healthmate`, copy the files into `app/src/main/java/...` and `res/layout` / `res/drawable`, add the Firebase Auth and Realtime Database dependencies, and connect your own Firebase project.

## Health risk predictor (experimental)

`health_risk_predictor.py` is a prototype backend idea for the app:

- Parses lab-report `.docx` files (CBC, lipid profile, HbA1c, sleep study and more) with regular expressions
- Flags out-of-range values and assigns a risk level
- Trains a **Random Forest** with cross-validation and explains its predictions with **SHAP**
- Generates health-improvement recommendations

**Stack:** pandas · scikit-learn · SHAP · Hugging Face Transformers · docx2txt. Before running it, update the hard-coded input and output paths in `main()`.

---
University mobile app development project, built by a team of three: Muhammad Anas, Ali Khan and Haider Rizvi.
