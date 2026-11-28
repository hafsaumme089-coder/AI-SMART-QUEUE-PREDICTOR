# Project overview

## Problem
Hospitals and railway stations experience fluctuating queues at registration, OPD, pharmacy, ticketing, entry gates and passenger services. Staff often lack a live view of queue load and waiting-time pressure.

## Proposed solution
A camera-based AI dashboard detects people, counts people whose footpoint lies within a configured queue region, estimates waiting time from service rate, and raises congestion alerts.

## Architecture
Camera / uploaded clip → OpenCV frame capture → YOLOv8 person detector → queue ROI filter → queue count → service-rate wait estimator → Streamlit dashboard + CSV event log.

## Core formulas
- Queue count: number of person detections whose bottom-center point falls inside the queue ROI.
- Estimated wait (minutes): queue count / service rate (people per minute).
- Congestion: High if queue count ≥ configured threshold; Moderate if ≥ 60% of threshold; otherwise Low.

## Demo scenarios
- Hospital: OPD registration, pharmacy, billing.
- Railway: ticket counter, station entry, platform access queue.

## Evaluation plan
Test on diverse videos and manually annotate frame-level counts. Report MAE for people count, precision/recall for person detection, alert latency, FPS, and wait-time error against observed service times. Split evaluation by camera angle, lighting, occlusion and crowd density.
