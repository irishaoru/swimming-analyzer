# FormReplay

## What it does

The app helps users to analyze their technique and form for gym exercises, using a combination of MediaPipe to detect joint locations, Python to calcualte angles from those points, and OpenAI API to interpret that data into real coaching feedback. 

## How to use it

Under the analyze tab, the user inputs the name of the exercise where it says "Exercise". They then import a short video of them performing that exercise in MP4 or MOV format (uploads up to 200 MiB/analyzes the first 60 seconds). The app will take some time to analyze the user's form and output the annotated video with MediaPipe layered over it as well as the actual feedback on how to improve. 

## Features I'm proudest of

1. Being able to use the app on a variety of exercises - At first, I hard coded it for squats, shoulder press and lounges becasue each exercise needed to be specifically defined for what is considered "one rep" as well as which joints would be appropriate to measure. (hip --> knee --> ankle for example) However, I decided to introduce the AI API in the beginning as well to determine which joints and rep rule to use, allowing the app to be more generalizable and take in many more exercises. 
2. The annotated replay with MediaPipe layered over it - This allows users to actually see what the angles look like and they can cross-refernece that with the AI feedback. 
3. The app can show when a measurement is missing - if a clip is messy for example, MediaPipe may cut out momentarily and then come back inaccurately measureing an angle. That led to a feature that can still count the rep while showing “Depth unavailable.”

## How to run it locally 
*Run the phone app with Expo Go and Render*
1. Before starting expo, create frontend/.env.local and set EXPO_PUBLIC_API_URL=https://gym-exercise-analyzer-s19b.onrender.com inside that file.
2. Create an Expo account if you don't already have one. 
3. Install Expo Go on your iphone and sign in with the same account as the one on your computer. 
4. From the repo root, run:
```
cd frontend
npm ci
npx expo login
npx expo start --go
```
5. Scan the QR code on a phone on the same WiFi.

## How secrets are handled

The OpenAI key lives in .env (gitignored), with .env.example as the template. The key is only used on the backend, never sent to the phone. On Render, OPENAI_API_KEY is set in the service's environment variables. 

## How I used AI for the project:
Anthropic Claude Sonnet 4.6:
- Helped me prototype SwimIQ and test whether MediaPipe could track swimmers. The swimming footage exposed multiple tracking and measuring angle problems, which led me to pivot to gym exercises.
- Built the first gym-analysis backend
Open AI Codex GPT 6.2 Sol:
- Helped me navigate issues I ran into while trying to test the backend locally on real clips. For example, in the first squat clip, I noticed that the overlap disappeared and came back with a suspicious 25 degree knee angle which was clearly incorrect. That led me to implement a rule that if something like that were to happen, a rep would sitll count while its depth woudl be marked as "unavailable."
- Built the Expo itnerface (frontend)
- Diagnosed Render failures (Render's Python environment was missing a Linux library that MediaPipe needs. Docker let me install that library)
- Reduced the video-processing workload because analysis kept failing. 
---

