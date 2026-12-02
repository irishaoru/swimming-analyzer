# FormReplay prompt log

## Tools used

Anthropic Claude Code (Claude Sonnet 4.6, as listed in the README) --> Phase 1's SwimIQ feasibility experiment, pivot to gym exercises, and initial gym analysis backend
OpenAI Codex (GPT-6.2 Sol, as listed in the README) --> Debugging from test clips, generalizing the analysis to cover many exercises, Expo frontend, Render deployment fixes, and test and documentation review
OpenAI API (`gpt-4.1-mini`) --> At runtime, proposes what to measure and how to count reps, then interprets the measurements for coaching

The prompt blocks below contain verbatim user text. The first is an excerpt of a longer SwimIQ brief. The outcome notes summarize what happened after each prompt.

## Phase 1: Swim IQ App

**Tool** — Claude Code

1. **Initial prompt**: 
~~~text
The application should use a hybrid approach combining computer vision, deterministic mathematical analysis, and multimodal generative AI.

Core Objectives

The application should allow users to:

Upload a short video of themselves swimming freestyle.

View an annotated version of the video with detected body landmarks and joint angles.

Receive quantitative swimming technique measurements.

Receive qualitative, timestamped AI-generated coaching feedback.

Identify potential technique issues and receive recommended corrective drills.

Interact with graphs and click feedback timestamps to navigate to relevant moments in the video.

Technology Stack

Use the following technologies unless there is a compelling technical reason to choose an alternative:

Frontend: React, TypeScript, and Vite

Backend: Python and FastAPI

Computer vision: MediaPipe Pose Landmarker

Video processing: OpenCV

Multimodal AI: Google Gemini API

Data visualization: Recharts

Automated testing: Pytest and, if appropriate, Vitest

Continuous integration: GitHub Actions

Store API keys securely in environment variables. Include a .env.example file and ensure secrets are excluded from version control.

Phase 1: Computer Vision Feasibility Experiment

Do not build the frontend yet. First, determine whether MediaPipe can reliably detect body landmarks in swimming footage.

Create a standalone Python script that:

Accepts a local MP4 video as input.

Extracts frames and timestamps using OpenCV.

Runs MediaPipe Pose Landmarker on video frames.

Identifies relevant landmarks, including shoulders, elbows, wrists, hips, and head landmarks.

Draws a skeletal overlay on the swimmer.

Calculates elbow angles using shoulder, elbow, and wrist coordinates.

Records landmark visibility and confidence information.

Exports an annotated video.

Exports timestamped measurements as JSON or CSV.

Reports the percentage of frames containing sufficiently reliable landmarks.

Account for image dimensions when calculating angles from normalized coordinates. Clearly distinguish estimated 2D projected angles from actual anatomical joint angles.

Make confidence and visibility thresholds configurable.

Provide instructions for installing dependencies and running the script on a sample video.
~~~

Gave Claude this initial prompt to help it get started with what I want. It built out a fully functioning application that I could then start testing swimming clips on locally. After testing it locally, Claude pointed out that some measurements were wrong, particularly when the forearm and upper arm line up so when the swimmer swings their arm around or when the upper arm or forearm is less than 40% of its usual length (for example if part of the arm is underwater). Claude proposed adding a check that rejects an arm whose segment lengths shrink below that swimmer's typical length in the clip so that it isn't inventing wrong data.

2. **Testing on a clip**:
~~~text
can you see the latest annotated run? i feel like some parts were not accurate particularly when the elbow and hand start to slowly line up and then a back view would be easier cuz mediapipe thinks it's like 1 degree or something but that's cuz they're in the same line but idk how to even prevent this?
~~~

~~~text
i'll try a diff angle and see if it works better
~~~

Tried testing it again on a side view clip this time instead of an overhead one with the new check  and other modifications Claude added. However, I realized that analyzing swimming was going to be inherently difficult because even from a side view because of the arm shrinking in size issue as the swimmer swings their arm around. There was also the issue of water splashing making the joint locations incorrect and thus the angles incorrect as well. 

## 2. Pivot to gym form analysis

**Tool** — Claude Code

~~~text
ok wait i kind of want to switch my project because this is trickier than i thought. it's similar but i wanna do like gym exercises like squats, shoulder press, bench press, lunges, etc and then have an algorithm analyze the person's form and then use the ai api to interpret that algorithm's data. how it will work is that the user can type in what exercise htey want analyzed and then input their video and get feedback. do you have the assignment guidelines? i will most likely fullfill the api requirements for both front-backend fcommunication and use of a third party api and then also the computer vision thing i guess. i wanna do expo/react native as well and be able to have it be a phone app but idk if that will be too complicated in combination with the ML thing and api
~~~

This changed the project from SwimIQ to a gym form analyzer. Claude helped build the initial FastAPI backend around squats, shoulder presses, and lunges. The intended input remained a user-selected exercise and video, and the plan was to keep tracking and measurement separate from coaching.

## 3. Use real footage to catch false reps and unreliable depth

**Tools** — Claude Code, then Codex after my Claude pro plan expired. 

Claude Code, after the first squat video was reported as 12 reps:

1. **First squat clip testing**
~~~text
there were only 8 reps i'm pretty sure
~~~

~~~text
what if i just require users to crop the video until reps start?
~~~

~~~text
so you're saying last rep messy because of the messy ground?
~~~

~~~text 
also it's a brief jump on the last rep cuz the lines disappear for a sec and then come back with the wrong 25 angle
~~~

~~~text
no i mean like if tracking stops for a sec and then comes back, you said to wait a few frames before determining whether they're accurate or not? how do i do that? do i just assume if taracking drops it's just missing or is there a way to determine whether when it comes back it's actually reliable?
~~~

Testing the first clip exposed separate problems with counting setup movements and measuring the bottom when tracking disappeared. Codex recommended using this rule: If the skeleton disappears during the bend or around the bottom, ignore the depth reading for that rep. If it disappears after you’ve already seen a clear bottom and started rising, keep the depth you measured.


2. **Used a second, clearner squat clip to see if same issues would arise**:

~~~text
ok before you implement that, i wanna try it on another video that might be more clear
~~~

~~~text
ok maybe just implement that feature with the drop out in case the shot isn't as clean as the one i imported
~~~

The clean clip tracked much more cleanly. The analyzer counted two squats and measured a knee angle in all 181 analyzed frames..  Users are also instructed to keep everything appropriate visible when filming and is mentioned in the Guide tab of the app. However, I wanted to still keep the rule if tracking disappears in case users' set up is messy.

## 4. Replace fixed form warnings and generalize the analysis

**Tool** — Codex

~~~text
i feel like mediapipe shohuld just measure objective angles and degree leans and depth and stuff and then the api uses the specific exercise form guidelines to interpret those measures
~~~

~~~text
so why was there a warning for the shoulder press again? i feel like mayben o warnings cuz those are just based on the app's defaults rather than technique
~~~

~~~text
can you remove those warnings or no?
~~~

~~~text
ok now should i test for lunges? ideally, the user would be able to import a video of any exercise and then tell the app the name of the exercise and have it analyze it so it's more generalizable rather than limited to just 3 exercises
~~~

~~~text
yea can you have openAI do both which joints to measure and also what counts as a rep for each exercise? once you implement this, i'll retest it on squats and shoulder press and then also a few other exercises to make sure it works
~~~

Removed the default MediaPipe warnings for certain angles because it wasn't really contributing to helping users with their technique. Also decided to bring in the OpenAI API into determining which joints otm easure and what counts as a rep for each exercise as well as interpreting the MediaPipe and Python work so that the app could take in more than just the 3 exercises I iniitally hardcoded (squats, shoulder press, lunges).

## 5. Build and test the phone interface

**Tools** — Codex 

1. **Initial build**:
~~~text
once it has deployed what should i work on? ake a separate reposiotyr for the front end?
~~~

~~~text
can you help me do this part
~~~

Had Codex help me build out the first iteration of the Expo Go frontend. 

2. **UI Modifications**:
~~~text
i want to fix the UI now to make it look more like a phone app. so there would be  little icons/tabs at the bottom. homepage should kinda be like these inspo where it gives like an overview of what the app does and what value it provides. 
~~~
(gave it 3 images as inspo)

~~~text
the app feels too static. add some animations maybe or like vids of people working out
~~~

The Expo interface was reorganized into Home, Analyze, and Guide tabs. The Home screen explains the annotated replay, measurements, and timestamped coaching. ImageGen produced an original squat image. The upload and replay flow was tested in Expo Go, which exposed a native upload bug that was fixed using Expo's file upload API.

## 6. Reduce the workload after the live deployment failed

**Tool** — Codex

~~~text
my profesor said i can maybe make it easier to run cuz like it's a video clip that has to be broken down into many individual frames so maybe something do like less frames per second (like 5 - 10) but still be able to capture the full movement or reduce quality of the image. does this make senseor do you think the reason it didn't work and failed it because of a diff reason
~~~

~~~text
can you chamge it to 10 fps
~~~

Render first failed to load a Linux library required by MediaPipe, which was addressed with a Docker deployment. A later 502 coincided with Render reporting that the instance exceeded its memory limit. The analysis rate changed from 15 to 10 fps, and subsequent changes reduced frame size (how much pixel data it works with per frame) before tracking and replay rendering. After redeployment, the previously failing phone upload worked. 

## 7. Verify tests and prepare the hand-in

**Tool** — Codex

~~~text
should i do test suite next? do you see the assigment and how to make it?
~~~

The existing backend suite had 57 passing tests, and GitHub Actions was verified on commit. For the demo and oral exam, examples worth distinguishing are the local automated tests, the deployed API checks, and real clips tested from Expo Go. Those checks cover different parts of the application.

## My contributions

I chose the pivot to gym exercises after testing swimming footage, compared the squat counts against the clip, identified the suspicious post-dropout angle, supplied UI references, deployed the backend to Render, and tested the video flow in Expo Go.

I modified frontend/src/app/analyze.tsx with some guidance from Codex. I added the selected video’s length and a warning for clips longer than 60 seconds. I also updated metricText() so squat depth displays as a percentage instead of a decimal. For Save feedback, I added the function and connected it to a button. It writes the coaching summary to a .txt file and opens the iPhone share menu so the user can save it in Files.
