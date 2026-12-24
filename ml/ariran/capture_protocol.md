# Aríran — Ọ̀pẹ̀lẹ̀ Photo Capture & Dataset Protocol

> **Owner:** Track C (Vision & Data)  
> **Goal:** Build a clean, realistic, leak-free dataset so **Aríran** achieves **≥ 95% whole-cast accuracy** (~99.4% per shell) in real indoor and stage lighting.

---

## 1. Golden Rule: Prevent Data Leakage!
**Never split photos randomly into train/val/test.** If two photos of the exact same cast on the same mat end up in both training and test sets, your accuracy score will look like 99% on paper and fail on stage.
- Every photo must record its **`chain_id`** (which physical *Ọ̀pẹ̀lẹ̀* chain) and **`session_id`** (which date/location/lighting shoot).
- **Train / Validation / Test splits are grouped strictly by `chain_id` and `session_id`.**

---

## 2. File Naming Convention
Save every raw photo using this exact format:
```text
chain{NN}_sess{NN}_{surface}_{light}_{seq}.jpg
```
Examples:
- `chain01_sess01_mat_daylight_001.jpg`
- `chain02_sess03_wood_warmbulb_042.jpg`

---

## 3. Diversity Checklist (First 100 → 400+ Photos)
Capture across **all** of these variations:
1. **Physical Chains:** At least **2–3 different *Ọ̀pẹ̀lẹ̀* chains** (e.g., seed shell, brass, cowrie/wood) so the model learns *open vs. closed*, not just one chain's color.
2. **Surfaces:** Woven mat (*ẹní*), wooden table, plain cloth, tiled floor, stage carpet.
3. **Lighting:** Natural daylight near window, overhead white LED, warm yellow bulb, mild side shadows.
4. **Angles & Distance:** Directly overhead (90°), slight tilt (70°–80°), close-up filling 80% of frame, and medium distance filling 50% of frame.
5. **Cast Configurations:** Do not photograph the same 3 casts repeatedly! Actively vary open/closed patterns so both classes have roughly **50/50 balance** across all 8 shell positions.
6. **Hard Cases (20% of dataset):** Slightly curved legs, mild glare on shiny shells, partially shadowed shells.

---

## 4. Labelling Rules (CVAT / Label Studio — Private Project)
Draw a tight bounding box around each of the 8 shells and assign exactly one of **3 classes**:
- `open` — Clearly concave / inner face up.
- `closed` — Clearly convex / outer shell up.
- `uncertain` — Blurry, heavily shadowed, or sideways (teaches Aríran to ask for a retake instead of guessing!).

---

## 5. Minimum Quality Bar Before Upload
- Hold the phone steady (no motion blur).
- Ensure **all 8 shells** are inside the frame with small breathing room around the edges.
- Do not include people's faces or private background items in raw training photos.
