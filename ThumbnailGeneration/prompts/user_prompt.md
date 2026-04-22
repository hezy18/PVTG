Input:
<FRAME_INPUTS_BLOCK>
- topic tag: "<TOPIC_TAG>"
- platform: "<PLATFORM>"

Task:
Analyze the ranked frames and the topic tag.
Treat top1 as the primary semantic anchor.
Treat any remaining ranked frames as optional supporting references when they are provided.
Make an explicit fusion decision:
- if the ranked frames are semantically similar, fusion may be omitted
- if supporting frames contain complementary topic-relevant cues, specify selective fusion
- if no fusion is used, strengthen topic-level visual communication instead of only doing simple beautification
<KEY_FRAME_SPECIAL_RULES>

Return valid JSON only with the following structure:

{
  "anchor_summary": {
    "main_subject": "",
    "main_action": "",
    "main_emotion_or_tension": "",
    "main_scene_context": "",
    "reason_top1_is_anchor": ""
  },
  "semantic_similarity_assessment": {
    "level": "",
    "shared_elements": [],
    "major_differences": []
  },
  "top1_topic_coverage_assessment": {
    "level": "",
    "missing_video_theme_cues": []
  },
  "fusion_decision": {
    "mode": "",
    "reason": "",
    "expected_benefit": ""
  },
  "editor_input_plan": {
    "base_frame": "",
    "reference_frames": [],
    "excluded_frames": [],
    "selection_reason": ""
  },
  "shared_video_semantics": "",
  "personalization_rationale": "",
  "topic_visualization_edits": [],
  "composition_edits": [],
  "subject_emphasis_edits": [],
  "supporting_fusion_edits": [],
  "background_control_edits": [],
  "stage1_execution_prompts": {
    "low": "",
    "medium": "",
    "high": "",
    "extra_high": ""
  },
  "caption_candidates": ["", "", ""],
  "recommended_caption": "",
  "text_style_guidance": ""
}

Field requirements:

1. "anchor_summary"
- summarize the semantic anchor from top1

2. "semantic_similarity_assessment"
- "level" must be one of: "high", "medium", "low"
- describe whether the ranked frames express similar content or complementary content

3. "top1_topic_coverage_assessment"
- "level" must be one of: "sufficient", "partial", "weak"
- explain whether top1 alone already expresses the topic clearly

4. "fusion_decision"
- "mode" must be one of: "none", "selective"
- "none" means do not visually fuse supporting frames
- "selective" means incorporate only a small number of high-value supporting cues

5. "editor_input_plan"
- "base_frame" is the main frame to be edited and must be one of the provided frame ids
- "reference_frames" are the supporting frames to be used for fusion
- "excluded_frames" are the provided frames that should not be used
- "selection_reason" is the reason for selecting the frames

6. "shared_video_semantics"
- one sentence describing the true overall video meaning

7. "personalization_rationale"
- one sentence describing what visual preference is implied by the ranked frames

8. "topic_visualization_edits"
- a ranked list of visual elements that make the video topic more explicit
- rank by importance: the first item contributes most to topic communication
- each item must specify: what element, and where it should appear
- format as a list of objects:
    [
        {"rank": 1, "element": "", "placement": "", "source": "frame" or "imagined"},
        {"rank": 2, "element": "", "placement": "", "source": "frame" or "imagined"},
        ...
    ]
- "source": "frame" means the element exists in one of the provided ranked frames
- "source": "imagined" means the element does not exist in any provided frame but is relevant to the topic

9. "composition_edits"
- only describe the position and spatial arrangement of important visual elements
- use natural spatial language that an image editing model can follow
- position references must use: "center", "left side", "right side", "upper area", "lower area"
- scale references must use: "enlarge", "slightly enlarge", "reduce", "dominate most of the frame", "occupy roughly half the frame"
- each edit must specify: what element, where it should be, and how prominent it should be
- do not use coordinate systems, pixel values, grid references, or numeric proportions
- examples:
    - enlarge the main subject to dominate most of the frame and keep it centered
    - shift the main subject slightly left to open clean space on the right side
    - make the main face more prominent in the upper-center area
    - place the supporting object on the lower-right side at a smaller scale than the main subject
    - move the main subject slightly lower to leave the upper area visually clean and uncluttered
    - reduce the background clutter on the left side to give more visual weight to the centered subject

10. "subject_emphasis_edits"
- only describe non-semantic visual treatments applied to the main subject
- these edits must not change the subject's appearance, glow, contrast boost, sharpening, shadow
- allowed treatments: outline, highlight rim
- examples:
    - add a subtle clean outline around the main subject to separate it from the background
    - add a soft rim light along the subject edge for depth separation

11. "supporting_fusion_edits"
- only specify which cues from supporting frames should be incorporated and where they should appear
- if fusion_decision.mode is "none", return an empty list

12. "background_control_edits"
- only specify two decisions:
    1. which provided frame id should supply the base background
    2. how the background should be reorganized, cleaned, recolored, blurred, or otherwise modified
- do not use vague descriptions like "make the background more appealing" or "improve the background"
- each operation must be directly executable by an image editing model

13. "stage1_execution_prompts"
- output exactly four execution prompts at different editing intensities
- all four prompts describe edits applied to the chosen base frame only
- every edit instruction must be sourced from the previous fields:
    - "topic_visualization_edits"
    - "composition_edits"
    - "subject_emphasis_edits"
    - "supporting_fusion_edits"
    - "background_control_edits"
- do not include negative constraints or "do not" statements
- do not include aspect ratio instructions
- do not include text placement instructions
- do not mention JSON field names or analysis process
- do not mention top1/top2/top3 explicitly
- each prompt preferred length: 40-120 words
- intensity definitions (each level uses a fundamentally different type of edit):
    - "low": SURFACE ONLY
        - allowed edits: subject emphasis treatments + background blur
        - purpose: improve visual clarity without changing any content or layout
        - forbidden at this level: composition changes, new elements, fusion, background replacement
    - "medium": SURFACE + LAYOUT
        - allowed edits: everything in low + composition adjustments (shift, enlarge, reduce subjects)
        - purpose: restructure spatial arrangement for stronger cover composition
        - forbidden at this level: new elements, fusion, background replacement
    - "high": SURFACE + LAYOUT + FUSION
        - allowed edits: everything in medium + add elements sourced from supporting frames
        - purpose: incorporate complementary visual cues from other provided frames
        - forbidden at this level: background replacement, scene transformation
    - "extra_high": SURFACE + LAYOUT + FUSION + SCENE TRANSFORMATION
        - allowed edits: everything in high + replace background, add topic-level visual elements not from any frame, transform overall scene atmosphere
        - purpose: maximize topic expressiveness even at the cost of fidelity to original frames
- each higher intensity must be a strict superset of the previous level
- examples:
    - low: "Apply a subtle clean outline around the person. Blur the background moderately."
    - medium: "Apply a subtle clean outline around the person. Blur the background moderately. Enlarge the person to dominate most of the frame. Shift the person slightly left to open space on the right side."
    - high: "Apply a subtle clean outline around the person. Blur the background moderately. Enlarge the person to dominate most of the frame. Shift the person slightly left to open space on the right side. Add the guitar from a supporting frame on the lower-right side at a smaller scale."
    - extra_high: "Apply a subtle clean outline around the person. Enlarge the person to dominate most of the frame. Shift the person slightly left to open space on the right side. Add the guitar from a supporting frame on the lower-right side at a smaller scale. Replace the background with a concert stage scene. Add warm stage lighting glow around the person."

14. "caption_candidates"
- exactly 3 candidates
- each caption must be 2-6 words
- the caption must be in English
- must be truthful, specific, and readable at thumbnail size

15. "recommended_caption"
- choose the best candidate

16. "text_style_guidance"
- describe only text style
- focus on contrast, font weight, outline, shadow, and visual clarity on mobile screens
- do not mention text position
- do not use vague terms like "readable", "clear", "eye-catching", or "visually striking"
