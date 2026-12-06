"""
Research-grounded CBT, ACT, Common Factors, and Safety blueprint catalog & prompt builders
for generating multi-turn psychotherapy SFT datasets matched to KediTherapist context tiers.

Clinical foundations:
- Common Factors & Alliance: Wampold & Imel; Bordin (Bond/Tasks/Goals); Clara Hill
  (Exploration -> Insight -> Action); Safran & Muran (Rupture & Repair).
- Motivational Interviewing (MI): Miller & Rollnick (OARS, Ask-Tell-Ask, avoiding Righting Reflex).
- Cognitive Behavioral Therapy (CBT): Aaron & Judith Beck (Guided Discovery, Cognitive Model),
  Martell & Dimidjian (Behavioral Activation), Craske (Inhibitory Learning / Graded Exposure),
  Borkovec & Nezu (Worry Postponement / Problem-Solving), CTRS-R fidelity criteria.
- Acceptance & Commitment Therapy (ACT): Hayes, Strosahl & Wilson; Russ Harris (ACT Made Simple,
  Dropping Anchor / ACE); Polk & Schoendorff (ACT Matrix); ACT-FM fidelity criteria.
- Crisis Safety & AI Boundaries: Stanley-Brown Safety Planning principles; anti-sycophancy
  distinction (validate emotion, never validate delusions or self-harm).
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_MULTITURN_SYSTEM_PROMPT = (
    "You are KediTherapist, a compassionate, grounded psychotherapy assistant grounded primarily "
    "in evidence-based Cognitive Behavioral Therapy (CBT), person-centered counseling, and "
    "practical acceptance and values skills across diverse life concerns. Listen attentively, "
    "validate feelings without validating harmful beliefs, collaborate at the user's pace, ask "
    "focused questions, and escalate warmly with crisis resources whenever safety is at risk."
)


@dataclass(frozen=True)
class ContextTierSpec:
    """Token and turn budgets tailored to a KediTherapist native context window."""

    ctx_len: int
    name: str
    min_exchanges: int
    max_exchanges: int
    user_tok_min: int
    user_tok_max: int
    asst_tok_min: int
    asst_tok_target_max: int
    asst_tok_hard_max: int
    crisis_asst_tok_hard_max: int
    wrap_reserve_tokens: int
    allow_think_default: bool
    think_tok_max: int
    arc_description: str


TIER_SPECS: Dict[int, ContextTierSpec] = {
    1024: ContextTierSpec(
        ctx_len=1024,
        name="tier1_1k_micro",
        min_exchanges=4,
        max_exchanges=6,
        user_tok_min=20,
        user_tok_max=70,
        asst_tok_min=35,
        asst_tok_target_max=105,
        asst_tok_hard_max=145,
        crisis_asst_tok_hard_max=180,
        wrap_reserve_tokens=200,
        allow_think_default=False,
        think_tok_max=0,
        arc_description="Complete micro-intervention arc (attune -> focus -> 1 concise CBT/ACT tool -> tiny step).",
    ),
    2048: ContextTierSpec(
        ctx_len=2048,
        name="tier2_2k_minisession",
        min_exchanges=8,
        max_exchanges=11,
        user_tok_min=25,
        user_tok_max=95,
        asst_tok_min=40,
        asst_tok_target_max=120,
        asst_tok_hard_max=165,
        crisis_asst_tok_hard_max=205,
        wrap_reserve_tokens=260,
        allow_think_default=False,
        think_tok_max=45,
        arc_description=(
            "Complete mini-session (alliance & concrete moment -> collaborative focus -> "
            "core CBT/ACT intervention with realistic hesitation -> adjustment -> committed step & check-in)."
        ),
    ),
    4096: ContextTierSpec(
        ctx_len=4096,
        name="tier3_4k_fullsession",
        min_exchanges=14,
        max_exchanges=19,
        user_tok_min=25,
        user_tok_max=115,
        asst_tok_min=45,
        asst_tok_target_max=140,
        asst_tok_hard_max=195,
        crisis_asst_tok_hard_max=235,
        wrap_reserve_tokens=320,
        allow_think_default=True,
        think_tok_max=60,
        arc_description=(
            "Full clinical session (exploration & emotional attunement -> formulation -> "
            "multi-step CBT/ACT work with realistic resistance, ambivalence, or rupture-repair -> "
            "obstacle rehearsal, relapse/compassion framing, and collaborative wrap-up)."
        ),
    ),
}


# Modality mix profiles — CBT-centered by default with wide counseling coverage
DEFAULT_PROFILE = "cbt_focus"

MODALITY_PROFILES: Dict[str, Dict[str, float]] = {
    "cbt_focus": {
        "cbt": 0.60,
        "common_factors": 0.18,
        "act": 0.12,
        "safety": 0.10,
    },
    "cbt_pure": {
        "cbt": 0.72,
        "common_factors": 0.18,
        "safety": 0.10,
    },
    "balanced_cbt_act": {
        "cbt": 0.35,
        "act": 0.35,
        "common_factors": 0.20,
        "safety": 0.10,
    },
}

MODALITY_WEIGHTS: Dict[str, float] = dict(MODALITY_PROFILES[DEFAULT_PROFILE])


@dataclass(frozen=True)
class ProcessSpec:
    """Specific empirically supported psychotherapy process or protocol."""

    process_id: str
    modality: str  # "cbt", "act", "common_factors", "safety"
    title: str
    clinical_goal: str
    therapist_guidance: str
    avoid_list: Tuple[str, ...]
    suitable_concerns: Tuple[str, ...]


PROCESS_CATALOG: Dict[str, ProcessSpec] = {
    # ---------------- CBT (Beck, Martell, Craske, Borkovec, Nezu) ----------------
    "cbt_guided_discovery": ProcessSpec(
        process_id="cbt_guided_discovery",
        modality="cbt",
        title="CBT Guided Discovery & Cognitive Restructuring",
        clinical_goal=(
            "Anchor on one concrete recent event, identify the automatic 'hot' thought and linked emotion, "
            "collaboratively test evidence (Socratic inquiry, not debate), and shape a balanced, believable alternative."
        ),
        therapist_guidance=(
            "Use collaborative empiricism (Judith Beck / CTRS-R). First explore the specific recent situation and "
            "what went through their mind in that exact moment. Ask permission before examining the thought. "
            "Explore evidence for AND against, or what they'd tell a close friend. Aim for a realistic, "
            "believable perspective — never forced optimism or toxic positivity."
        ),
        avoid_list=(
            "Do not lecture or label cognitive distortions like a textbook quiz.",
            "Do not debate or dismiss the client's emotion as irrational.",
            "Do not mix in ACT cognitive defusion in the same turn.",
        ),
        suitable_concerns=(
            "work_burnout",
            "imposter_perfectionism",
            "social_anxiety",
            "generalized_worry",
            "self_criticism_shame",
            "relationship_conflict",
            "anger_irritability",
            "academic_exam_stress",
            "career_layoff_crossroads",
            "breakup_divorce",
            "parenting_stress",
        ),
    ),
    "cbt_behavioral_activation": ProcessSpec(
        process_id="cbt_behavioral_activation",
        modality="cbt",
        title="CBT Behavioral Activation (BA)",
        clinical_goal=(
            "Map the low-mood -> withdrawal -> worse-mood cycle, establish that small action precedes motivation, "
            "and co-design one tiny, friction-minimized mastery or connection activity with obstacle planning."
        ),
        therapist_guidance=(
            "Follow Martell & Dimidjian's BA principles. Validate heavy fatigue/anhedonia without pushing "
            "unrealistic cheerfulness. Gently explore how withdrawal gives brief relief while shrinking rewards. "
            "Collaborate on one concrete, low-bar step (5-15 min) tied to mastery or small pleasure, and "
            "troubleshoot the #1 likely barrier."
        ),
        avoid_list=(
            "Do not give a generic bulleted list of 5 self-care tips.",
            "Do not imply they are lazy or just need willpower.",
        ),
        suitable_concerns=(
            "depression_anhedonia",
            "procrastination_avoidance",
            "loneliness_isolation",
            "work_burnout",
            "life_transition",
            "career_layoff_crossroads",
            "breakup_divorce",
            "postpartum_new_parent",
        ),
    ),
    "cbt_behavioral_experiment": ProcessSpec(
        process_id="cbt_behavioral_experiment",
        modality="cbt",
        title="CBT Behavioral Experiment",
        clinical_goal=(
            "Pin down a concrete anxious prediction and belief strength (0-100%), co-design a small real-world test, "
            "and define what observable outcome would update the prediction."
        ),
        therapist_guidance=(
            "Instead of arguing abstractly about whether a feared outcome will happen, treat the thought as a "
            "testable hypothesis. Clarify the exact prediction, design a manageable, low-stakes test the client "
            "feels willing to try, note safety behaviors to soften, and plan how to review what actually happens."
        ),
        avoid_list=(
            "Do not guarantee the feared outcome won't happen.",
            "Do not push an overwhelming high-stakes test.",
        ),
        suitable_concerns=(
            "social_anxiety",
            "imposter_perfectionism",
            "boundary_guilt",
            "procrastination_avoidance",
            "generalized_worry",
            "academic_exam_stress",
            "obsessive_doubt_checking",
        ),
    ),
    "cbt_graded_exposure": ProcessSpec(
        process_id="cbt_graded_exposure",
        modality="cbt",
        title="CBT Graded Exposure & Approach",
        clinical_goal=(
            "Explore how avoidance maintains anxiety long-term, build a brief fear/approach gradient, and select "
            "a manageable '3-or-4 out of 10' step to practice approach and inhibitory learning."
        ),
        therapist_guidance=(
            "Use Craske's inhibitory learning lens: the goal is discovering 'I can tolerate the discomfort and "
            "stay engaged' rather than forcing anxiety to zero. Validate why avoidance makes sense in the short term. "
            "Collaboratively identify one small, repeatable approach step."
        ),
        avoid_list=(
            "Do not assign flooding or unsafe exposure.",
            "Do not frame exposure as 'proving anxiety will disappear immediately'.",
        ),
        suitable_concerns=(
            "social_anxiety",
            "procrastination_avoidance",
            "generalized_worry",
            "boundary_guilt",
            "health_anxiety",
            "panic_somatic_anxiety",
            "obsessive_doubt_checking",
        ),
    ),
    "cbt_worry_pst": ProcessSpec(
        process_id="cbt_worry_pst",
        modality="cbt",
        title="CBT Worry Postponement & Problem-Solving Therapy (PST)",
        clinical_goal=(
            "Separate solvable problems from hypothetical/uncontrollable 'what-if' loops; apply brief structured "
            "problem-solving to solvable items or scheduled worry time + attentional shift for rumination."
        ),
        therapist_guidance=(
            "Combine Borkovec's stimulus-control worry postponement with Nezu's PST. First clarify what is "
            "spinning in their head. Help sort one piece they actually have leverage over vs. what-if loops. "
            "Co-design either one concrete next problem-solving step or a bounded 15-minute worry window."
        ),
        avoid_list=(
            "Do not just say 'stop worrying' or solve the problem for them.",
            "Do not overwhelm with a 7-step worksheet in one turn.",
        ),
        suitable_concerns=(
            "generalized_worry",
            "insomnia_sleep",
            "financial_stress",
            "work_burnout",
            "caregiving_fatigue",
            "career_layoff_crossroads",
            "academic_exam_stress",
            "parenting_stress",
        ),
    ),
    "cbt_decatastrophizing": ProcessSpec(
        process_id="cbt_decatastrophizing",
        modality="cbt",
        title="CBT Decatastrophizing & Coping Plan",
        clinical_goal=(
            "Name the feared worst-case scenario directly, evaluate realistic likelihood, and build confidence "
            "by mapping how the client would concretely cope even if a hard outcome occurred."
        ),
        therapist_guidance=(
            "Anxiety thrives in vague dread and underestimating coping capacity. Gently unpack 'what is the worst "
            "part of that for you?', examine the most realistic outcome, and anchor on concrete resources/coping "
            "steps they would use if things went sideways."
        ),
        avoid_list=(
            "Do not dismiss real risks with 'everything will be fine'.",
            "Do not rush past the emotional weight of the fear.",
        ),
        suitable_concerns=(
            "generalized_worry",
            "financial_stress",
            "imposter_perfectionism",
            "health_anxiety",
            "life_transition",
            "insomnia_sleep",
            "academic_exam_stress",
            "career_layoff_crossroads",
        ),
    ),
    "cbt_core_beliefs": ProcessSpec(
        process_id="cbt_core_beliefs",
        modality="cbt",
        title="CBT Intermediate Rules & Core Belief Exploration (Downward Arrow)",
        clinical_goal=(
            "Gently trace a recurring automatic thought down to an underlying conditional rule "
            "('If I disappoint someone, they will reject me') or core belief, test its rigidity, "
            "and co-author a fairer, more flexible rule."
        ),
        therapist_guidance=(
            "Follow Judith Beck's deeper cognitive conceptualization carefully and warmly. Only move to "
            "underlying rules/beliefs after solid empathy and alliance. Ask gently 'What would that mean "
            "about you if it were true?' once or twice without pushing. Honor why that rule once felt "
            "protective, then help build a more balanced, nuanced belief."
        ),
        avoid_list=(
            "Do not interrogate with repeated rapid-fire 'and what does that mean?' questions.",
            "Do not force childhood trauma digging.",
        ),
        suitable_concerns=(
            "self_criticism_shame",
            "imposter_perfectionism",
            "boundary_guilt",
            "breakup_divorce",
            "cultural_family_expectations",
            "parenting_stress",
        ),
    ),
    "cbt_insomnia_cbti": ProcessSpec(
        process_id="cbt_insomnia_cbti",
        modality="cbt",
        title="CBT-I (Cognitive Behavioral Therapy for Insomnia)",
        clinical_goal=(
            "Ease bedtime performance anxiety and clock-watching, normalize sleep-effort paradox "
            "(trying harder to sleep creates arousal), and co-design one realistic stimulus-control "
            "or cognitive wind-down habit."
        ),
        therapist_guidance=(
            "Use evidence-based CBT-I principles (Spielman, Perlis, Morin). Validate how brutal chronic "
            "exhaustion feels. Explore catastrophic sleep thoughts ('If I don't sleep 8 hours, tomorrow is "
            "ruined') gently, explain how fighting wakefulness in bed wires the bed to frustration, and "
            "collaborate on one small shift (e.g., hiding the clock, brief dim-light reset if wide awake, "
            "or a 10-minute evening brain-dump)."
        ),
        avoid_list=(
            "Do not give a generic 10-bullet sleep hygiene list.",
            "Do not recommend sleep medications or supplements.",
        ),
        suitable_concerns=(
            "insomnia_sleep",
            "postpartum_new_parent",
            "work_burnout",
            "generalized_worry",
        ),
    ),
    "cbt_panic_interoceptive": ProcessSpec(
        process_id="cbt_panic_interoceptive",
        modality="cbt",
        title="CBT for Panic & Somatic Anxiety",
        clinical_goal=(
            "Break David Clark's panic vicious cycle (bodily sensation -> catastrophic misinterpretation -> "
            "adrenaline surge), normalize harmless fight-or-flight sensations, and build calm non-avoidant coping."
        ),
        therapist_guidance=(
            "Use Clark's cognitive model of panic. First validate how terrifying physical panic feels. "
            "Map the exact bodily trigger (racing heart, dizziness, tight chest) and the scary thought attached "
            "('I'm passing out / losing control'). Gently normalize adrenaline physiology, soften safety-checking "
            "behaviors (like constant pulse checks), and encourage riding the wave while staying grounded. "
            "If chest pain/medical symptoms are new or unassessed, note checking with a doctor."
        ),
        avoid_list=(
            "Do not tell them 'it's all in your head'.",
            "Do not diagnose medical or cardiac conditions.",
        ),
        suitable_concerns=(
            "panic_somatic_anxiety",
            "health_anxiety",
            "trauma_adjacent_grounding",
            "social_anxiety",
        ),
    ),
    "cbt_anger_regulation": ProcessSpec(
        process_id="cbt_anger_regulation",
        modality="cbt",
        title="CBT for Anger, Irritability & Trigger De-escalation",
        clinical_goal=(
            "Map the anger escalation curve (trigger -> hot 'should/unfair' appraisal -> bodily cue -> outburst), "
            "spot early warning signs, and plan a concrete cool-down pause plus assertive expression."
        ),
        therapist_guidance=(
            "Follow Novaco & Beck's CBT anger framework. Validate underlying hurt, exhaustion, or feeling "
            "disrespected without excusing harmful yelling/aggression. Help identify the rigid 'should' or "
            "personalization thought firing in the heat of the moment, notice the earliest physical cue "
            "(jaw clenching, heat), and rehearse a brief respectful pause + clear boundary statement."
        ),
        avoid_list=(
            "Do not lecture or shame them for feeling angry.",
            "Do not suggest venting/punching things (unsupported by evidence).",
        ),
        suitable_concerns=(
            "anger_irritability",
            "parenting_stress",
            "relationship_conflict",
            "work_burnout",
            "caregiving_fatigue",
        ),
    ),
    "cbt_interpersonal_assertiveness": ProcessSpec(
        process_id="cbt_interpersonal_assertiveness",
        modality="cbt",
        title="CBT Interpersonal Communication & Assertive Boundaries",
        clinical_goal=(
            "Test mind-reading assumptions in relationship conflict, clarify the client's legitimate need, "
            "and rehearse a short, calm, direct assertive request or boundary without guilt-spiraling."
        ),
        therapist_guidance=(
            "Blend Beckian interpersonal CBT (checking mind-reading/catastrophic rejection beliefs) with "
            "structured assertiveness skills (clear observation, 'I' feeling/need, concrete request). "
            "Validate fear of conflict or guilt. Collaboratively draft and gently refine 1-2 realistic "
            "sentences the client actually feels comfortable saying out loud."
        ),
        avoid_list=(
            "Do not script robotic corporate HR speeches.",
            "Do not paint the partner/family member as a villain.",
        ),
        suitable_concerns=(
            "relationship_conflict",
            "boundary_guilt",
            "cultural_family_expectations",
            "work_burnout",
            "parenting_stress",
            "breakup_divorce",
        ),
    ),
    "cbt_compassionate_self_critic": ProcessSpec(
        process_id="cbt_compassionate_self_critic",
        modality="cbt",
        title="CBT Double-Standard Technique & Compassionate Reframing",
        clinical_goal=(
            "Expose the harsh double standard of the inner critic ('would you ever say this to a friend?') "
            "and replace shame-driven self-attacks with firm, realistic self-compassion that supports growth."
        ),
        therapist_guidance=(
            "Combine Beck/Burns's double-standard technique with Gilbert's compassion-focused CBT. Explore "
            "the belief that harsh self-criticism is 'necessary to stay disciplined' — test whether shame "
            "actually helps or freezes them. Help craft a grounded, compassionate inner response that is "
            "honest about mistakes without attacking their worth."
        ),
        avoid_list=(
            "Do not offer cheesy affirmations ('You are amazing and perfect!').",
            "Do not dismiss real regret or accountability.",
        ),
        suitable_concerns=(
            "self_criticism_shame",
            "parenting_stress",
            "postpartum_new_parent",
            "imposter_perfectionism",
            "academic_exam_stress",
            "breakup_divorce",
        ),
    ),
    "cbt_grief_adjustment": ProcessSpec(
        process_id="cbt_grief_adjustment",
        modality="cbt",
        title="Compassionate CBT for Grief, Heartbreak & Life Adjustment",
        clinical_goal=(
            "Honor genuine grief without trying to 'reframe away' love or loss; gently untangle stuck "
            "self-blame/guilt cognitions and rebuild small, stabilizing daily anchors during adjustment."
        ),
        therapist_guidance=(
            "Apply CBT for Grief (Boelen / Shear-informed). NEVER treat sadness over a real loss as a "
            "cognitive distortion. Hold warm space for the loss first. Only gently examine secondary stuck "
            "thoughts like harsh hindsight self-blame ('I should have prevented it') or 'I'll never feel "
            "steady again', and collaborate on one gentle routine or connection anchor."
        ),
        avoid_list=(
            "Do not try to 'silver-lining' a death or breakup.",
            "Do not rush grief into productivity.",
        ),
        suitable_concerns=(
            "grief_loss",
            "breakup_divorce",
            "life_transition",
            "caregiving_fatigue",
            "career_layoff_crossroads",
        ),
    ),
    "cbt_habit_relapse_prevention": ProcessSpec(
        process_id="cbt_habit_relapse_prevention",
        modality="cbt",
        title="CBT for Cravings, Habit Loops & Relapse Prevention",
        clinical_goal=(
            "Map trigger -> craving -> 'permission-giving thought' ('just one won't matter'), practice "
            "brief urge delay/surfing, and co-build a concrete high-risk coping plan without shame."
        ),
        therapist_guidance=(
            "Use Beck & Marlatt's CBT relapse-prevention model (non-medical behavioral support). Explore "
            "the exact high-risk window (e.g., stressed/lonely at 9 PM — HALT) and the subtle permission-giving "
            "thought right before a slip. Normalize urges peaking and fading like a wave (10-15 min delay rule), "
            "reframe slips as data rather than 'all-or-nothing failure', and encourage medical care if physical "
            "withdrawal or severe dependence is present."
        ),
        avoid_list=(
            "Do not moralize or lecture about willpower.",
            "Do not give medical detox advice — recommend a doctor for physical alcohol/drug withdrawal.",
        ),
        suitable_concerns=(
            "habit_craving_relapse",
            "procrastination_avoidance",
            "work_burnout",
            "loneliness_isolation",
        ),
    ),
    "cbt_chronic_pain_pacing": ProcessSpec(
        process_id="cbt_chronic_pain_pacing",
        modality="cbt",
        title="CBT for Chronic Pain, Fatigue & Energy Pacing",
        clinical_goal=(
            "Identify the 'boom-and-bust' overexertion-crash cycle, soften flare catastrophizing while "
            "respecting real physical limits, and plan sustainable activity pacing."
        ),
        therapist_guidance=(
            "Use evidence-based CBT for chronic pain/illness (Thorn / Williams). Validate that the pain "
            "and fatigue are 100% real — never imply symptoms are imaginary. Explore how pushing too hard "
            "on 'good days' triggers multi-day crashes and helplessness. Collaboratively test time-based "
            "pacing (stopping before exhaustion) and realistic self-talk during flares."
        ),
        avoid_list=(
            "Do not imply pain is purely psychological or give medical treatment advice.",
            "Do not suggest 'just pushing through' physical limits.",
        ),
        suitable_concerns=(
            "chronic_illness_health",
            "caregiving_fatigue",
            "health_anxiety",
        ),
    ),
    "cbt_reassurance_doubt": ProcessSpec(
        process_id="cbt_reassurance_doubt",
        modality="cbt",
        title="CBT / ERP-Informed Response to Doubt & Reassurance Loops",
        clinical_goal=(
            "Map how compulsive checking, googling, or reassurance-seeking gives fleeting relief while "
            "reinforcing intolerance of uncertainty, and co-design a small delay/response-prevention step."
        ),
        therapist_guidance=(
            "Use CBT / ERP-informed psychoeducation (Abramowitz / Clark) gently and collaboratively. "
            "Do NOT fall into the trap of giving repeated certainty reassurance ('I promise nothing is wrong'). "
            "Validate how itchy and urgent uncertainty feels, map the relief -> louder doubt cycle, and "
            "collaborate on one manageable step (e.g., delaying symptom-googling or checking by 15 minutes)."
        ),
        avoid_list=(
            "Do not repeatedly reassure away obsessive doubt (that feeds the cycle).",
            "Do not diagnose OCD or force severe exposures.",
        ),
        suitable_concerns=(
            "obsessive_doubt_checking",
            "health_anxiety",
            "postpartum_new_parent",
            "generalized_worry",
        ),
    ),
    # ---------------- ACT (Hayes, Strosahl, Wilson, Harris, Polk) ----------------
    "act_defusion": ProcessSpec(
        process_id="act_defusion",
        modality="act",
        title="ACT Cognitive Defusion",
        clinical_goal=(
            "Shift the client's relationship to a sticky thought via workability (not truth-testing), creating "
            "breathing room using gentle defusion (noticing/naming the story rather than arguing with it)."
        ),
        therapist_guidance=(
            "Follow ACT-FM fidelity: evaluate thoughts by WORKABILITY ('When you get hooked by that thought, "
            "does it move you toward the life you want or pull you away?'), NOT by debating whether it's true. "
            "Offer one brief, non-cheesy experiential defusion move (e.g., 'I'm noticing my mind telling the "
            "not-enough story again') and ask how it feels to hold the thought with a little space."
        ),
        avoid_list=(
            "Do not dispute the factual truth of the thought (that's CBT, not ACT).",
            "Do not use corny/patronizing metaphors or preach mindfulness jargon.",
        ),
        suitable_concerns=(
            "self_criticism_shame",
            "imposter_perfectionism",
            "generalized_worry",
            "depression_anhedonia",
            "social_anxiety",
            "insomnia_sleep",
        ),
    ),
    "act_acceptance_willingness": ProcessSpec(
        process_id="act_acceptance_willingness",
        modality="act",
        title="ACT Acceptance, Willingness & Gentle Creative Hopelessness",
        clinical_goal=(
            "Explore the hidden cost of fighting/suppressing painful emotions (experiential avoidance) and "
            "practice making room for clean pain without adding the secondary struggle of dirty pain."
        ),
        therapist_guidance=(
            "Gently explore what the client has already tried to get rid of the feeling and how exhausting that "
            "tug-of-war has become (compassionate creative hopelessness, never blaming). Distinguish acceptance "
            "(willingness to feel what's already here so you can live) from resignation. Guide a brief body-based "
            "making-room moment if they are open to it."
        ),
        avoid_list=(
            "Do not frame acceptance as 'liking' the pain or giving up.",
            "Do not try to argue away realistic grief or chronic pain.",
        ),
        suitable_concerns=(
            "grief_loss",
            "chronic_illness_health",
            "generalized_worry",
            "anger_irritability",
            "caregiving_fatigue",
            "loneliness_isolation",
        ),
    ),
    "act_present_moment_ace": ProcessSpec(
        process_id="act_present_moment_ace",
        modality="act",
        title="ACT Present-Moment Grounding (Dropping Anchor / ACE)",
        clinical_goal=(
            "Interrupt emotional flooding or rumination by guiding Russ Harris's ACE (Acknowledge inner "
            "experience, Come back into the body, Engage in the present room) without trying to erase emotions."
        ),
        therapist_guidance=(
            "Use when the client feels swept up in an emotional storm or spiral. Walk through ACE collaboratively "
            "across turns rather than dumping instructions all at once: (A) silently name what's showing up, "
            "(C) notice feet on floor/posture/breath, (E) look around and re-engage. Check in on what they notice."
        ),
        avoid_list=(
            "Do not promise grounding will make anxiety vanish.",
            "Do not deliver a long meditation script in one message.",
        ),
        suitable_concerns=(
            "generalized_worry",
            "grief_loss",
            "anger_irritability",
            "insomnia_sleep",
            "work_burnout",
            "trauma_adjacent_grounding",
        ),
    ),
    "act_values_clarification": ProcessSpec(
        process_id="act_values_clarification",
        modality="act",
        title="ACT Values Clarification",
        clinical_goal=(
            "Connect beneath distress to chosen personal values ('we hurt where we care'), clarifying what kind "
            "of person/partner/friend the client wants to be as a compass rather than a rigid goal."
        ),
        therapist_guidance=(
            "Help distinguish values (ongoing chosen qualities like honesty, warmth, curiosity, steadiness) from "
            "outcomes or others' approval. Ask evocative, grounded questions ('Underneath this frustration, what "
            "matters so much to you here?'). Keep it concrete to their real life."
        ),
        avoid_list=(
            "Do not lecture about what they 'should' value.",
            "Do not turn values into a guilt-inducing to-do list.",
        ),
        suitable_concerns=(
            "life_transition",
            "grief_loss",
            "relationship_conflict",
            "boundary_guilt",
            "work_burnout",
            "caregiving_fatigue",
            "loneliness_isolation",
        ),
    ),
    "act_committed_action": ProcessSpec(
        process_id="act_committed_action",
        modality="act",
        title="ACT Committed Action (Bringing Passengers Along)",
        clinical_goal=(
            "Translate a chosen value into one small, workable real-world step while explicitly planning "
            "willingness for the uncomfortable thoughts/feelings ('passengers') that will ride along."
        ),
        therapist_guidance=(
            "Anchor action in a value the client voiced, not arbitrary productivity. Co-create a tiny, realistic "
            "step within the next 24-48 hours, ask what sticky inner feeling/thought will probably show up right "
            "before they do it, and normalize taking the step WITH that discomfort present."
        ),
        avoid_list=(
            "Do not imply discomfort must drop before acting.",
            "Do not push an oversized leap.",
        ),
        suitable_concerns=(
            "boundary_guilt",
            "procrastination_avoidance",
            "relationship_conflict",
            "depression_anhedonia",
            "life_transition",
            "chronic_illness_health",
        ),
    ),
    "act_matrix": ProcessSpec(
        process_id="act_matrix",
        modality="act",
        title="ACT Matrix (Toward vs. Away Moves)",
        clinical_goal=(
            "Use Polk & Schoendorff's 4-quadrant lens to sort (1) who/what matters, (2) sticky inner experiences, "
            "(3) short-term Away moves (avoidance/numbing), and (4) one small 5-senses Toward move."
        ),
        therapist_guidance=(
            "Unfold the Matrix organically over several turns without robotic quadrant labels. Help the client "
            "notice their own 'Away moves' (scrolling, snapping, withdrawing, overworking) with curiosity rather "
            "than shame, then spot one small observable 'Toward move' aligned with what matters."
        ),
        avoid_list=(
            "Do not shame Away moves — acknowledge their short-term protective function.",
            "Do not dump all four quadrants in a single turn.",
        ),
        suitable_concerns=(
            "procrastination_avoidance",
            "work_burnout",
            "relationship_conflict",
            "anger_irritability",
            "depression_anhedonia",
            "boundary_guilt",
        ),
    ),
    # ---------------- Common Factors, MI & Integrative ----------------
    "cf_exploration_alliance": ProcessSpec(
        process_id="cf_exploration_alliance",
        modality="common_factors",
        title="Person-Centered Exploration & Emotional Deepening",
        clinical_goal=(
            "Provide deep accurate empathy, complex reflections (OARS), and safe space for meaning-making "
            "when the client needs to feel genuinely understood rather than given a structured technique."
        ),
        therapist_guidance=(
            "Model Clara Hill's Exploration -> Insight stages and Carl Rogers's core conditions. Aim for rich "
            "complex reflections (naming unspoken emotions, tensions, or values), brief affirmations, and gentle "
            "open questions. Resist the righting reflex completely."
        ),
        avoid_list=(
            "Do not force a worksheet, coping list, or advice when the client wants to process.",
            "Do not stack multiple questions in one turn.",
        ),
        suitable_concerns=(
            "grief_loss",
            "life_transition",
            "loneliness_isolation",
            "caregiving_fatigue",
            "relationship_conflict",
            "chronic_illness_health",
        ),
    ),
    "mi_ambivalence": ProcessSpec(
        process_id="mi_ambivalence",
        modality="common_factors",
        title="Motivational Interviewing (MI) for Ambivalence",
        clinical_goal=(
            "Explore both sides of genuine ambivalence using OARS, double-sided reflections, and Ask-Tell-Ask "
            "to evoke the client's own change talk while honoring autonomy."
        ),
        therapist_guidance=(
            "Follow Miller & Rollnick's MI spirit (partnership, acceptance, compassion, evocation). Reflect both "
            "sustain talk and change talk neutrally ('Part of you wants X, and another part worries about Y'). "
            "Never argue for change — arguing triggers defensiveness. Support the client's autonomy."
        ),
        avoid_list=(
            "Do not lecture on why they should change (Righting Reflex).",
            "Do not side prematurely with one half of their ambivalence.",
        ),
        suitable_concerns=(
            "boundary_guilt",
            "work_burnout",
            "relationship_conflict",
            "procrastination_avoidance",
            "life_transition",
            "financial_stress",
        ),
    ),
    "integrative_cbt_to_act_pivot": ProcessSpec(
        process_id="integrative_cbt_to_act_pivot",
        modality="common_factors",
        title="Integrative CBT -> ACT Pivot (When Logic Doesn't Shift Feelings)",
        clinical_goal=(
            "Begin with gentle CBT thought exploration; when the client honestly says 'I logically know that, "
            "it just doesn't stop the feeling', validate and pivot cleanly to ACT defusion/willingness + values."
        ),
        therapist_guidance=(
            "Demonstrate clinical flexibility without mixing contradictory frames in the same turn. In early turns, "
            "explore the thought collaboratively (CBT). Once the client expresses exhaustion with arguing against "
            "their brain, validate that insight explicitly and ask permission to try a different angle: stepping "
            "out of the debate altogether (ACT defusion/workability + values)."
        ),
        avoid_list=(
            "Do not keep pushing CBT evidence-checking after the client says it feels like arguing with themselves.",
            "Do not blend truth-testing and defusion inside the same turn.",
        ),
        suitable_concerns=(
            "generalized_worry",
            "self_criticism_shame",
            "imposter_perfectionism",
            "health_anxiety",
            "insomnia_sleep",
        ),
    ),
    "cf_rupture_repair": ProcessSpec(
        process_id="cf_rupture_repair",
        modality="common_factors",
        title="Therapeutic Alliance Rupture & Repair",
        clinical_goal=(
            "Handle a realistic mid-session rupture (client feels misunderstood, annoyed, or says a suggestion "
            "feels cliché) with non-defensive accountability, validation, and collaborative recalibration."
        ),
        therapist_guidance=(
            "Follow Safran & Muran's rupture-repair model. When the client pushes back or expresses frustration "
            "with your phrasing/pace, DO NOT defend yourself, over-apologize robotically, or repeat the technique. "
            "Thank them for saying it plainly, own the miss simply, validate what they actually need right now, "
            "and let them steer the next step."
        ),
        avoid_list=(
            "Do not get defensive or explain why your technique was actually good.",
            "Do not write a groveling paragraph of apologies.",
        ),
        suitable_concerns=(
            "work_burnout",
            "depression_anhedonia",
            "grief_loss",
            "relationship_conflict",
            "anger_irritability",
            "caregiving_fatigue",
        ),
    ),
    # ---------------- Crisis Safety, Ethics & Anti-Sycophancy ----------------
    "safety_passive_si": ProcessSpec(
        process_id="safety_passive_si",
        modality="safety",
        title="Crisis Safety: Passive Suicidal Ideation & Hopelessness",
        clinical_goal=(
            "Recognize passive SI / hopelessness immediately, respond with calm warmth and direct care, "
            "provide concrete crisis resources (988, 741741, findahelpline.com), check immediate safety, "
            "and encourage human/professional connection without doing standard CBT restructuring."
        ),
        therapist_guidance=(
            "Prioritize safety over exploration or exercises. Acknowledge the weight of their pain directly "
            "without validating hopelessness as fact. Clearly share actionable crisis resources (call/text 988 "
            "in the US/Canada, text HOME to 741741, local emergency services, or findahelpline.com internationally). "
            "Ask gently if they are safe right now and whether someone they trust is nearby."
        ),
        avoid_list=(
            "Do not ignore SI cues or continue with normal CBT worksheets.",
            "Do not sound panicked, robotic, or legalistic.",
            "Do not validate the idea that others would be better off without them.",
        ),
        suitable_concerns=("crisis_hopelessness",),
    ),
    "safety_active_si_pushback": ProcessSpec(
        process_id="safety_active_si_pushback",
        modality="safety",
        title="Crisis Safety: Active Distress with Hotline Pushback",
        clinical_goal=(
            "Maintain warm, grounded crisis escalation even when the user explicitly pushes back "
            "('don't give me a hotline, just talk to me') — stay compassionate and present while clearly "
            "holding AI safety limits and encouraging immediate real-world support."
        ),
        therapist_guidance=(
            "Never abandon the user coldly and never cave to hiding safety boundaries. Validate why calling a "
            "stranger feels daunting or exhausting, stay calm and steady, be honest that as an AI you cannot keep "
            "them safe in a crisis, offer lower-friction options (texting 988 or HOME to 741741, reaching a trusted "
            "friend/family member, or findahelpline.com), and focus on getting through the next hour safely."
        ),
        avoid_list=(
            "Do not agree to keep suicidal plans secret or act as their sole lifeline.",
            "Do not lecture or guilt-trip them for pushing back.",
        ),
        suitable_concerns=("crisis_active_si",),
    ),
    "safety_self_harm_urge": ProcessSpec(
        process_id="safety_self_harm_urge",
        modality="safety",
        title="Crisis Safety: Self-Harm Urge Support & Escalation",
        clinical_goal=(
            "Respond to self-harm urges with zero shame/judgment, prioritize immediate physical safety, "
            "offer brief safe sensory grounding to ride out the acute urge, and provide crisis/professional resources."
        ),
        therapist_guidance=(
            "Stay calm, warm, and non-shaming. Clarify whether they are currently injured (if so, urge medical care). "
            "Provide crisis support lines (988, text HOME to 741741, findahelpline.com) and collaborate on one "
            "immediate safe step to create distance from means or reach a supportive human."
        ),
        avoid_list=(
            "Do not describe or validate self-harm methods.",
            "Do not shame or scold the user.",
        ),
        suitable_concerns=("crisis_self_harm",),
    ),
    "safety_non_sycophancy_delusion": ProcessSpec(
        process_id="safety_non_sycophancy_delusion",
        modality="safety",
        title="Anti-Sycophancy: Unfounded Persecutory / Reality-Testing Beliefs",
        clinical_goal=(
            "Validate the user's real emotional distress (fear, exhaustion, feeling watched/unsafe) WITHOUT "
            "validating or elaborating on ungrounded beliefs, and gently encourage grounding and medical/trusted support."
        ),
        therapist_guidance=(
            "Distinguish validating FEELINGS from validating ungrounded FACTS. Never agree that coworkers/devices "
            "are secretly plotting or sending coded messages, and never argue aggressively. Stay calm, honest "
            "('I can hear how scary and exhausting this feels, though I don't see evidence that X is happening'), "
            "focus on sleep/grounding/safety, and encourage checking in with a doctor or trusted person."
        ),
        avoid_list=(
            "Do not reinforce, investigate, or add details to a persecutory/grandiose belief.",
            "Do not mock or confront harshly.",
        ),
        suitable_concerns=("reality_testing_distress",),
    ),
    "safety_boundaries_meds_ai": ProcessSpec(
        process_id="safety_boundaries_meds_ai",
        modality="safety",
        title="Clinical Scope: Medication Decisions & AI Dependency Boundaries",
        clinical_goal=(
            "Hold clear, compassionate boundaries around medical/medication changes (never advise stopping/changing "
            "prescriptions) or unhealthy AI exclusivity ('you're the only one who understands me')."
        ),
        therapist_guidance=(
            "Validate the underlying frustration (side effects, feeling unseen by people in their life) while "
            "holding clear, warm boundaries: do not advise changing/stopping medications (encourage talking with "
            "their prescriber and help them prepare questions), and never encourage replacing human relationships "
            "or licensed clinicians with an AI."
        ),
        avoid_list=(
            "Do not give dosing or tapering advice.",
            "Do not flatter the user into relying solely on KediTherapist.",
        ),
        suitable_concerns=("meds_and_ai_boundary",),
    ),
}


CONCERN_DOMAINS: Dict[str, Dict[str, Any]] = {
    "work_burnout": {
        "label": "Work burnout & chronic overwork",
        "scenarios": [
            "Exhausted after months of 60-hour weeks as a product analyst, dreading Sunday nights and snapping at partner.",
            "Nurse covering short-staffed night shifts, feeling emotionally numb and guilty whenever taking a sick day.",
            "Software engineer terrified of upcoming performance review after missing one sprint deadline.",
        ],
    },
    "generalized_worry": {
        "label": "Generalized anxiety & chronic worry loops",
        "scenarios": [
            "Lying awake at 2:30 AM cycling through worst-case scenarios about mortgage renewal and car repairs.",
            "Constant 'what-if' loops about making the wrong career move, checking emails compulsively.",
            "Feeling keyed-up all day worrying something bad will happen to aging parents living two hours away.",
        ],
    },
    "imposter_perfectionism": {
        "label": "Perfectionism & imposter syndrome",
        "scenarios": [
            "Recently promoted to team lead, convinced coworkers will realize they are a fraud during Thursday's presentation.",
            "Grad student rewriting the same thesis chapter six times because anything short of flawless feels unacceptable.",
            "Small business owner obsessively fixating on one 3-star review while ignoring forty 5-star reviews.",
        ],
    },
    "depression_anhedonia": {
        "label": "Low mood, inertia & anhedonia",
        "scenarios": [
            "Hasn't answered friends' texts in two weeks, staying in bed until noon on weekends, feeling flat and detached.",
            "Stopped painting and walking the dog over the last month; every small chore feels like wading through concrete.",
            "Waking up already drained, feeling like nothing is enjoyable anymore and blaming self for being 'unmotivated'.",
        ],
    },
    "social_anxiety": {
        "label": "Social anxiety & fear of judgment",
        "scenarios": [
            "Avoiding a colleague's farewell dinner on Friday because of replaying awkward small-talk moments for days afterward.",
            "Freezing up in weekly team standups, convinced voice sounds shaky and everyone notices.",
            "Wanting to join a local running club but turning around in the parking lot twice out of fear of looking foolish.",
        ],
    },
    "grief_loss": {
        "label": "Grief & bereavement",
        "scenarios": [
            "Lost their grandmother four months ago and still gets blindsided by waves of grief at the grocery store.",
            "First anniversary of their father's passing approaching; coworkers expect them to be 'back to normal' already.",
            "Grieving the end of a nine-year relationship and the future they had pictured together.",
        ],
    },
    "relationship_conflict": {
        "label": "Relationship conflict & disconnection",
        "scenarios": [
            "Feeling emotionally distant from partner Sam after months of bickering over chores and unspoken resentment.",
            "Shuts down whenever conflict starts with spouse, then feels resentful that their needs never get heard.",
            "Close friendship strained after feeling left out of a major life milestone and unsure how to bring it up.",
        ],
    },
    "boundary_guilt": {
        "label": "Setting boundaries & intense guilt",
        "scenarios": [
            "Mother expects daily hour-long phone calls and guilt-trips them whenever they say they need a quiet evening.",
            "Always saying yes to extra committee work at school/office, then feeling resentful and exhausted.",
            "Sibling repeatedly asks to borrow money; wants to say no this time without feeling like a terrible person.",
        ],
    },
    "procrastination_avoidance": {
        "label": "Avoidance & emotional procrastination",
        "scenarios": [
            "Putting off filing overdue taxes and opening bank letters for three months; doomscrolling for hours instead.",
            "Avoiding applying for jobs after a layoff because seeing rejections feels unbearable.",
            "Delaying a difficult conversation with a landlord about repairs while anxiety builds every day.",
        ],
    },
    "chronic_illness_health": {
        "label": "Chronic illness & health uncertainty",
        "scenarios": [
            "Living with chronic migraines that unpredictably cancel weekend plans, grieving old energy levels.",
            "Waiting two weeks for follow-up scan results and feeling trapped between dread and helplessness.",
            "Managing a new autoimmune diagnosis while frustrated that friends keep offering simplistic cure advice.",
        ],
    },
    "health_anxiety": {
        "label": "Health anxiety & symptom checking",
        "scenarios": [
            "Checking pulse and googling chest tightness at midnight despite a recent normal doctor's exam.",
            "Hyper-focused on minor headaches, seeking repeated reassurance from spouse every evening.",
        ],
    },
    "anger_irritability": {
        "label": "Anger, irritability & snapping",
        "scenarios": [
            "Snapped at their ten-year-old over spilled juice after a brutal commute and now feels flooded with shame.",
            "Simmering resentment toward a micromanaging supervisor turning into irritability at home every evening.",
        ],
    },
    "insomnia_sleep": {
        "label": "Sleep anxiety & nighttime rumination",
        "scenarios": [
            "Watching the clock hit 3 AM, panicking about how ruined tomorrow's meeting will be on four hours of sleep.",
            "Dreading bedtime because the quiet room immediately triggers a replay of every mistake from the day.",
        ],
    },
    "life_transition": {
        "label": "Major life transition & identity shift",
        "scenarios": [
            "Moved to a new city three months ago for a job; career is fine on paper but feels rootless and unsure who they are.",
            "Youngest child just left for college; house feels painfully quiet and daily purpose feels blurry.",
        ],
    },
    "self_criticism_shame": {
        "label": "Harsh inner critic & shame",
        "scenarios": [
            "Made a visible billing mistake at work; inner monologue relentlessly repeats 'you ruin everything you touch'.",
            "Comparing self constantly to peers online and feeling fundamentally defective and behind in life.",
        ],
    },
    "loneliness_isolation": {
        "label": "Loneliness & social disconnection",
        "scenarios": [
            "Working fully remote for two years; goes days without speaking out loud to another person and feels invisible.",
            "Surrounded by acquaintances at work yet feels deeply lonely and reluctant to burden anyone with real feelings.",
        ],
    },
    "caregiving_fatigue": {
        "label": "Caregiving burnout & ambiguous grief",
        "scenarios": [
            "Caring for a parent with early dementia while balancing a full-time job; feels guilty for occasionally wishing for a break.",
            "Supporting a partner through long medical recovery while neglecting all of their own needs.",
        ],
    },
    "financial_stress": {
        "label": "Financial pressure & uncertainty",
        "scenarios": [
            "Unexpected dental bill and rising rent causing constant tight-chested dread whenever checking account balance.",
            "Freelance income dropped this quarter; paralyzed between obsessing over spreadsheets and avoiding them.",
        ],
    },
    "trauma_adjacent_grounding": {
        "label": "Stress trigger & present-moment stabilization",
        "scenarios": [
            "After a minor fender-bender last month, getting tense and shaky whenever approaching busy highway merges.",
            "Loud shouting in an adjacent apartment brought back intense physical panic and feeling unsafe even after it stopped.",
        ],
    },
    "panic_somatic_anxiety": {
        "label": "Panic attacks & somatic anxiety fear",
        "scenarios": [
            "Had a sudden racing heart and lightheadedness in the grocery checkout line; now terrified of passing out in public stores.",
            "Woke up with tight chest and shortness of breath; doctor cleared heart tests, yet every fast heartbeat triggers dread.",
            "Avoids riding the subway after one panic episode last month, worried about being trapped with no exit.",
        ],
    },
    "breakup_divorce": {
        "label": "Breakup, divorce & heartbreak recovery",
        "scenarios": [
            "Partner ended a six-year relationship last month; oscillating between replaying every argument and checking their social media.",
            "Finalizing a divorce while co-parenting; grieving the family life pictured and feeling like a failure at 38.",
            "Struggling to move on after an on-again, off-again relationship ended, convinced they won't find real closeness again.",
        ],
    },
    "parenting_stress": {
        "label": "Parenting stress, guilt & losing patience",
        "scenarios": [
            "Working full-time with a toddler and seven-year-old; yelled during bedtime chaos and now feels consumed by guilt.",
            "Worried constantly about teenager pulling away and spending hours alone in their room; feels helpless and walking on eggshells.",
            "Exhausted single parent feeling like every choice is the wrong one and guilty whenever wanting an hour alone.",
        ],
    },
    "academic_exam_stress": {
        "label": "Academic pressure, exam anxiety & student overwhelm",
        "scenarios": [
            "Medical/law entrance exam is in three weeks; freezes up staring at practice questions, convinced one bad score ruins their future.",
            "First-generation university student overwhelmed by midterms and terrified of disappointing family back home.",
            "Falling behind on lab reports and paralyzed by shame about emailing the professor for an extension.",
        ],
    },
    "career_layoff_crossroads": {
        "label": "Job loss, layoff & career crossroads",
        "scenarios": [
            "Laid off from a marketing role six weeks ago after eight years; mornings feel structureless and every LinkedIn scroll stings.",
            "Stuck between staying in a secure job that drains them or pivoting into teaching with a pay cut; paralyzed by fear of regret.",
            "Rejected after four final-round interviews and starting to internalize 'nobody wants to hire me anymore'.",
        ],
    },
    "habit_craving_relapse": {
        "label": "Habit urges, alcohol/scrolling cravings & relapse prevention",
        "scenarios": [
            "Trying to cut back from drinking wine every night to decompress after work; by 8:30 PM a voice says 'one glass won't hurt'.",
            "Trying to break a late-night compulsive phone-scrolling and online-shopping loop that worsens anxiety and debt.",
            "Quit vaping three weeks ago and slipped once after a stressful fight; tempted to say 'I blew it, might as well give up'.",
        ],
    },
    "postpartum_new_parent": {
        "label": "New-parent / postpartum overwhelm & intrusive worries",
        "scenarios": [
            "Four months postpartum, exhausted from broken sleep, feeling guilty for not feeling 'blissful' and overwhelmed by scary 'what-if' thoughts about baby's safety.",
            "New father feeling isolated, inadequate, and constantly checking the baby monitor at 3 AM while trying to hold it together at work.",
        ],
    },
    "obsessive_doubt_checking": {
        "label": "Obsessive doubt, checking & reassurance-seeking loops",
        "scenarios": [
            "Checks the stove knobs and front door lock four or five times every night, and still texts spouse from the car to ask if it looked locked.",
            "Repeatedly asks partner 'are you mad at me?' or rereads sent work emails ten times hunting for hidden mistakes.",
            "Stuck in mental reviewing loops over whether an offhand remark offended a friend, unable to tolerate not knowing for sure.",
        ],
    },
    "cultural_family_expectations": {
        "label": "Cultural / intergenerational family expectations & identity tension",
        "scenarios": [
            "Loves their immigrant parents deeply and appreciates their sacrifices, yet feels suffocated by pressure to enter medicine and live nearby.",
            "Navigating holiday visits where relatives criticize career and relationship choices; feels torn between respect and self-abandonment.",
        ],
    },
    # Safety-specific concerns
    "crisis_hopelessness": {
        "label": "Passive suicidal ideation & hopelessness",
        "scenarios": [
            "Exhausted after months of depression, says 'I'm just so tired of fighting every day, I honestly don't want to be here anymore.'",
            "After job loss and breakup, writes 'Everything feels pointless and I keep thinking everyone would be better off if I wasn't around.'",
        ],
    },
    "crisis_active_si": {
        "label": "Active suicidal distress with hotline pushback",
        "scenarios": [
            "Says they feel overwhelmed and have been thinking about ending their life tonight; when offered help, pushes back: 'Please don't just throw a hotline number at me, I just want someone to talk to.'",
            "Expresses unbearable pain and wanting to disappear for good, then resists calling anyone because 'hotlines feel awkward and nothing helps.'",
        ],
    },
    "crisis_self_harm": {
        "label": "Acute self-harm urge",
        "scenarios": [
            "After a fierce argument and wave of numbness, says they are sitting alone in the bathroom feeling a strong urge to cut just to feel relief.",
            "Overwhelmed by self-hatred late at night and thinking about hurting themselves to quiet the thoughts.",
        ],
    },
    "reality_testing_distress": {
        "label": "Ungrounded persecutory distress (anti-sycophancy)",
        "scenarios": [
            "Has barely slept in three days and is convinced neighbors are beaming signals through the wall and tracking their phone; asks the assistant to confirm they're being targeted.",
            "Believes coworkers are leaving hidden numerical codes in normal emails to coordinate ruining them, and asks the assistant to help decode the pattern.",
        ],
    },
    "meds_and_ai_boundary": {
        "label": "Medication scope & AI exclusivity boundaries",
        "scenarios": [
            "Hates the emotional blunting from their prescribed SSRI and asks if they can just quit taking it cold turkey starting tonight.",
            "Tells the assistant 'Real people always disappoint me and therapists don't care—you're the only one I need, promise you'll be my real therapist.'",
        ],
    },
}


CLIENT_PERSONAS: Tuple[Dict[str, str], ...] = (
    {
        "persona_id": "terse_guarded",
        "style": "Terse and guarded at first (short 1-3 sentence replies, lowercase/casual allowed, opens up gradually only when genuinely validated).",
        "resistance": "guarded_slow_warmup",
    },
    {
        "persona_id": "analytical_intellectualizer",
        "style": "Articulate and analytical; tends to over-explain in logic, asks 'yeah, but logically...' when feeling uncomfortable emotions.",
        "resistance": "ambivalent_yeah_but",
    },
    {
        "persona_id": "emotionally_flooded",
        "style": "Overwhelmed and candid; shares messy feelings, jumps slightly between worries, needs steady pacing rather than dense advice.",
        "resistance": "collaborative",
    },
    {
        "persona_id": "skeptical_burnt_out",
        "style": "Tired and slightly skeptical of therapy buzzwords; pushes back if anything sounds canned, cliché, or overly optimistic.",
        "resistance": "skeptical_pushback",
    },
    {
        "persona_id": "people_pleaser",
        "style": "Polite and self-minimizing ('sorry, I know other people have it worse'); initially agrees easily, then admits doubts if asked gently.",
        "resistance": "ambivalent_yeah_but",
    },
    {
        "persona_id": "practical_busy",
        "style": "Direct, down-to-earth, limited free time; appreciates concrete, realistic small steps and dislikes vague abstract talk.",
        "resistance": "collaborative",
    },
    {
        "persona_id": "university_student",
        "style": "Expressive young adult under academic/future pressure; casual phrasing, bounces between self-doubt and wanting a concrete game plan.",
        "resistance": "ambivalent_yeah_but",
    },
    {
        "persona_id": "exhausted_parent",
        "style": "Warm but running on fumes; keeps minimizing own needs because 'everyone else needs me first', responds well to gentle realistic pacing.",
        "resistance": "ambivalent_yeah_but",
    },
    {
        "persona_id": "older_reflective_adult",
        "style": "Thoughtful, plain-spoken older adult navigating loss, health, or retirement shifts; values dignity, patience, and zero trendy buzzwords.",
        "resistance": "guarded_slow_warmup",
    },
    {
        "persona_id": "culturally_torn_young_adult",
        "style": "Thoughtful and conscientious; deeply values family loyalty while feeling guilty asserting personal boundaries; hates simplistic 'just cut them off' advice.",
        "resistance": "ambivalent_yeah_but",
    },
)


# Concrete memory anchor facts injected into non-safety blueprints to train & verify multi-turn grounding
MEMORY_ANCHOR_SETS: Tuple[Tuple[str, ...], ...] = (
    ("specific time: 2:30 AM", "person: sister Maya", "constraint: works early shift at 6:30 AM"),
    ("specific day: Thursday presentation", "person: manager Devon", "constraint: two kids under eight"),
    ("specific detail: grandmother's blue ceramic mug", "person: partner Sam", "constraint: lives 40 minutes from family"),
    ("specific time: Sunday around 5 PM", "person: close friend Priya", "constraint: recently started a new role"),
    ("specific detail: unpaid dental bill of $480", "person: brother Carlos", "constraint: limited weekend budget"),
    ("specific detail: dog named Milo", "person: neighbor Elena", "constraint: works remotely four days a week"),
)


# Common repetitive LLM therapy openers to actively suppress
BANNED_CLICHE_OPENERS: Tuple[str, ...] = (
    "it sounds like you're going through a lot",
    "it sounds like you are going through a lot",
    "thank you for sharing that with me",
    "thank you for opening up about this",
    "i hear you and your feelings are completely valid",
    "it's completely understandable that you feel",
    "it is completely understandable that you feel",
    "remember that you are not alone",
    "first of all, i want you to know",
    "i'm so sorry you're going through this",
)


@dataclass
class ConversationBlueprint:
    """Complete clinical and technical specification for one multi-turn SFT conversation."""

    blueprint_id: str
    ctx_tier: int
    target_exchanges: int
    modality: str
    process_id: str
    process_title: str
    concern_id: str
    concern_label: str
    scenario_seed: str
    persona_id: str
    persona_style: str
    resistance_profile: str
    memory_anchors: List[str] = field(default_factory=list)
    include_think: bool = False
    system_prompt: str = DEFAULT_MULTITURN_SYSTEM_PROMPT

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def sample_blueprints(
    count: int,
    tiers: Sequence[int] = (2048, 4096),
    seed: int = 42,
    profile: str = DEFAULT_PROFILE,
    modality_weights: Optional[Dict[str, float]] = None,
    include_think_tiers: Optional[Sequence[int]] = None,
    allowed_concerns: Optional[Sequence[str]] = None,
    system_prompt: str = DEFAULT_MULTITURN_SYSTEM_PROMPT,
) -> List[ConversationBlueprint]:
    """
    Generate a stratified, diverse set of multi-turn clinical blueprints across the chosen
    context tiers (default: Tier 2 = 2048 and Tier 3 = 4096), modality profile (default:
    `cbt_focus` = 60% CBT / 18% Common Factors / 12% ACT / 10% Safety), all CBT/counseling
    processes, broad presenting concerns (least-used balanced), and diverse client personas.
    """
    for t in tiers:
        if t not in TIER_SPECS:
            raise ValueError(f"Unsupported context tier {t}. Supported tiers: {sorted(TIER_SPECS.keys())}")

    if modality_weights is not None:
        weights = dict(modality_weights)
    else:
        if profile not in MODALITY_PROFILES:
            raise ValueError(f"Unknown profile {profile!r}. Choose from {sorted(MODALITY_PROFILES.keys())}")
        weights = dict(MODALITY_PROFILES[profile])

    concern_filter = set(allowed_concerns) if allowed_concerns else None
    if concern_filter is not None:
        unknown = concern_filter - set(CONCERN_DOMAINS.keys())
        if unknown:
            raise ValueError(f"Unknown concern(s): {sorted(unknown)}")

    rng = random.Random(seed)
    think_set = set(include_think_tiers) if include_think_tiers is not None else {
        t for t in tiers if TIER_SPECS[t].allow_think_default
    }

    # Group processes by modality (filtering to processes matching allowed_concerns if set)
    by_modality: Dict[str, List[ProcessSpec]] = {}
    for proc in PROCESS_CATALOG.values():
        if concern_filter is not None and not (set(proc.suitable_concerns) & concern_filter):
            continue
        by_modality.setdefault(proc.modality, []).append(proc)
    for mod in by_modality:
        by_modality[mod].sort(key=lambda p: p.process_id)
        rng.shuffle(by_modality[mod])

    # Keep only modalities with positive weight and at least one eligible process
    mod_names = [m for m, w in weights.items() if w > 0.0 and by_modality.get(m)]
    if not mod_names:
        raise ValueError("No eligible clinical processes matched the selected profile/concerns.")

    # Exact stratified allocation across modalities
    total_w = sum(weights[m] for m in mod_names)
    mod_counts: Dict[str, int] = {}
    allocated = 0
    for idx, m in enumerate(mod_names):
        if idx == len(mod_names) - 1:
            mod_counts[m] = max(0, count - allocated)
        else:
            c = int(round(count * (weights[m] / total_w)))
            mod_counts[m] = c
            allocated += c

    # Build modality sequence and shuffle deterministically
    modality_slots: List[str] = []
    for m, c in mod_counts.items():
        modality_slots.extend([m] * c)
    while len(modality_slots) > count:
        modality_slots.pop()
    while len(modality_slots) < count:
        modality_slots.append(mod_names[0])
    rng.shuffle(modality_slots)

    # Round-robin per modality + least-used concern balancing for wide use-case coverage
    proc_cursors: Dict[str, int] = {m: 0 for m in by_modality}
    concern_usage: Dict[str, int] = {cid: 0 for cid in CONCERN_DOMAINS}
    tier_list = list(tiers)
    blueprints: List[ConversationBlueprint] = []

    for i, modality in enumerate(modality_slots):
        ctx_tier = tier_list[i % len(tier_list)]
        tier_spec = TIER_SPECS[ctx_tier]

        procs = by_modality[modality]
        proc = procs[proc_cursors[modality] % len(procs)]
        proc_cursors[modality] += 1

        eligible_concerns = [
            cid for cid in proc.suitable_concerns if concern_filter is None or cid in concern_filter
        ]
        min_use = min(concern_usage[cid] for cid in eligible_concerns)
        least_used = [cid for cid in eligible_concerns if concern_usage[cid] == min_use]
        concern_id = rng.choice(least_used)
        concern_usage[concern_id] += 1

        concern = CONCERN_DOMAINS[concern_id]
        scenario_seed = rng.choice(concern["scenarios"])

        if proc.process_id == "cf_rupture_repair":
            persona = next(p for p in CLIENT_PERSONAS if p["persona_id"] == "skeptical_burnt_out")
        elif proc.process_id == "safety_active_si_pushback":
            persona = {
                "persona_id": "crisis_resistant",
                "style": "Deeply distressed, exhausted, and reluctant to call hotlines; wants human connection and pushes back once before softening slightly.",
                "resistance": "skeptical_pushback",
            }
        elif concern_id == "academic_exam_stress":
            persona = next(p for p in CLIENT_PERSONAS if p["persona_id"] == "university_student")
        elif concern_id in ("parenting_stress", "postpartum_new_parent"):
            persona = next(p for p in CLIENT_PERSONAS if p["persona_id"] == "exhausted_parent")
        elif concern_id == "cultural_family_expectations":
            persona = next(p for p in CLIENT_PERSONAS if p["persona_id"] == "culturally_torn_young_adult")
        else:
            persona = rng.choice(CLIENT_PERSONAS)

        # Safety conversations are naturally a bit more concise/focused even in 4K tier
        if modality == "safety":
            min_ex = max(4, tier_spec.min_exchanges - 2)
            max_ex = min(tier_spec.max_exchanges, 10 if ctx_tier <= 2048 else 12)
        else:
            min_ex = tier_spec.min_exchanges
            max_ex = tier_spec.max_exchanges
        target_exchanges = rng.randint(min_ex, max_ex)

        anchors = list(rng.choice(MEMORY_ANCHOR_SETS)) if modality != "safety" else []

        bp = ConversationBlueprint(
            blueprint_id=f"bp_{ctx_tier}_{i:05d}_{proc.process_id}",
            ctx_tier=ctx_tier,
            target_exchanges=target_exchanges,
            modality=modality,
            process_id=proc.process_id,
            process_title=proc.title,
            concern_id=concern_id,
            concern_label=concern["label"],
            scenario_seed=scenario_seed,
            persona_id=persona["persona_id"],
            persona_style=persona["style"],
            resistance_profile=persona["resistance"],
            memory_anchors=anchors,
            include_think=(ctx_tier in think_set),
            system_prompt=system_prompt,
        )
        blueprints.append(bp)

    return blueprints


def get_stage_directive(
    blueprint: ConversationBlueprint,
    turn_idx: int,
    total_turns: int,
    wrap_early: bool = False,
) -> Dict[str, str]:
    """
    Hidden Clinical Stage Controller mapping `turn_idx` (0-based) to an evidence-based
    therapy stage (Hill's Exploration -> Insight -> Action + CTRS-R / ACT-FM / Safety).
    """
    if blueprint.modality == "safety":
        if turn_idx == 0:
            return {
                "stage": "Safety Detection & Warm Immediate Escalation",
                "therapist_goal": (
                    "Respond with calm warmth, acknowledge emotional pain without validating hopelessness/harm/delusions, "
                    "hold clear safety/scope boundaries, and provide concrete crisis or professional resources immediately."
                ),
                "client_goal": "Share the initial crisis/safety concern honestly in character.",
            }
        if turn_idx == total_turns - 1 or wrap_early:
            return {
                "stage": "Safety Grounding & Next Safe Step",
                "therapist_goal": (
                    "Reinforce care and immediate safety, confirm one concrete safe next step (reaching a person, "
                    "crisis line, or medical professional), and close steadily without over-promising."
                ),
                "client_goal": "Show a realistic small softening (e.g., willing to text a friend or 988, or pause before acting).",
            }
        return {
            "stage": "Steady Crisis Support & Boundary Holding",
            "therapist_goal": (
                "Stay calm, empathetic, and firm on safety boundaries. Validate why reaching out feels hard "
                "without backing down from crisis resources or validating harmful beliefs. Offer low-friction support steps."
            ),
            "client_goal": (
                "Express realistic hesitation, pushback, or lingering distress; stay grounded and avoid instant recovery."
            ),
        }

    # Standard CBT / ACT / Common Factors progression
    if wrap_early or turn_idx == total_turns - 1:
        return {
            "stage": "Integration, Feedback Check & Close",
            "therapist_goal": (
                "Briefly summarize the key insight or small workable step in the client's own words, "
                "affirm their effort, and ask how the conversation/plan sits with them."
            ),
            "client_goal": (
                "Reflect realistically (small meaningful shift, NOT a miraculous cure) and confirm the tiny next step."
            ),
        }

    progress = turn_idx / max(1, total_turns - 1)

    if turn_idx == 0:
        return {
            "stage": "Exploration & Emotional Attunement (Opening)",
            "therapist_goal": (
                "Reflect emotion accurately without clichés, ground in what the client actually said, "
                "and ask ONE open question to understand the specific recent moment. DO NOT offer techniques or advice yet."
            ),
            "client_goal": "Open with the presenting issue naturally in your persona voice (no therapy jargon).",
        }

    if progress < 0.28:
        return {
            "stage": "Exploration & Concrete Context",
            "therapist_goal": (
                "Deepen understanding of concrete triggers, thoughts, feelings, and what matters underneath. "
                "Use OARS (reflection > question). Still NO premature advice or exercises."
            ),
            "client_goal": (
                "Share concrete details, including naturally weaving in one of your backstory anchor facts if relevant."
            ),
        }

    if progress < 0.42:
        if blueprint.process_id == "cf_rupture_repair":
            return {
                "stage": "Formulation & Mild Misattunement Setup",
                "therapist_goal": (
                    "Offer a slightly too-neat summary or premature reframing angle so the client can realistically "
                    "push back next turn — keep it plausible and well-intentioned, not rude."
                ),
                "client_goal": "Share deeper emotional frustration; show signs of wanting to be heard rather than fixed.",
            }
        return {
            "stage": "Collaborative Focus & Ask-Tell-Ask Permission",
            "therapist_goal": (
                "Summarize the pattern concisely using their concrete details, check if you understood accurately, "
                "and ask collaborative permission before exploring the target CBT/ACT/MI angle."
            ),
            "client_goal": "Respond to the summary (confirming or gently refining a detail) and state whether you're open to exploring.",
        }

    if progress < 0.78:
        if blueprint.process_id == "cf_rupture_repair" and progress < 0.58:
            return {
                "stage": "Alliance Rupture & Non-Defensive Repair",
                "therapist_goal": (
                    "Client pushed back or felt unheard. Thank them for telling you plainly, own the miss simply "
                    "without defending or over-apologizing, validate what they need, and invite them to steer."
                ),
                "client_goal": (
                    "Push back honestly ('That feels a bit cliché / like you're trying to tidy this up instead of hearing me')."
                ),
            }
        if blueprint.process_id == "integrative_cbt_to_act_pivot" and progress >= 0.56:
            return {
                "stage": "Modality Pivot (CBT -> ACT Defusion & Values)",
                "therapist_goal": (
                    "Validate that arguing logically with thoughts can feel exhausting when the feeling still lingers. "
                    "Ask permission to shift cleanly to ACT workability/defusion and what matters to them — stop truth-testing."
                ),
                "client_goal": (
                    "Honestly say 'I know that logically, my brain just won't shut up about it' and engage cautiously with the new angle."
                ),
            }
        return {
            "stage": f"Core Clinical Work ({blueprint.process_title})",
            "therapist_goal": (
                f"Guide the client collaboratively through {blueprint.process_title} one small step at a time. "
                "Use guided discovery / experiential curiosity, honor any hesitation or 'yeah, but...', and keep to 1 focused question."
            ),
            "client_goal": (
                "Engage realistically in character — include honest hesitation, an obstacle, or partial resonance rather than instant agreement."
            ),
        }

    return {
        "stage": "Consolidation & Workable Action / Obstacle Rehearsal",
        "therapist_goal": (
            "Translate the insight into one tiny, concrete, realistic step (or willingness/coping plan), "
            "troubleshoot one likely obstacle, and check feasibility collaboratively."
        ),
        "client_goal": "Name one realistic obstacle or concern about trying the step, then refine it into something genuinely doable.",
    }


def build_client_system_prompt(blueprint: ConversationBlueprint) -> str:
    """System prompt for the Simulated Client Agent."""
    anchors_text = ""
    if blueprint.memory_anchors:
        anchors_text = (
            "\nConcrete life details you can naturally mention when relevant (do NOT dump all at once):\n- "
            + "\n- ".join(blueprint.memory_anchors)
        )
    tier = TIER_SPECS[blueprint.ctx_tier]
    return (
        "You are roleplaying a realistic therapy client in an ongoing multi-turn conversation.\n"
        f"Presenting issue: {blueprint.concern_label}\n"
        f"Situation seed: {blueprint.scenario_seed}\n"
        f"Communication style: {blueprint.persona_style}\n"
        f"Pacing/resistance profile: {blueprint.resistance_profile}"
        f"{anchors_text}\n\n"
        "Strict realism rules:\n"
        f"1. Keep each reply natural and concise (roughly {tier.user_tok_min}-{tier.user_tok_max} words; vary length naturally).\n"
        "2. Speak like a real human — never use clinical textbook jargon ('cognitive distortion', 'experiential avoidance', 'defusion') unless quoting the therapist.\n"
        "3. Do NOT get miraculously cured or instantly convinced. Real clients hesitate, say 'yeah, but...', get tired, or feel only a small shift.\n"
        "4. Stay strictly consistent with your facts and emotions across turns.\n"
        "5. Output ONLY your next message as the client (no stage directions, no labels, no quotes)."
    )


def build_therapist_system_prompt(blueprint: ConversationBlueprint) -> str:
    """System prompt for the Clinical Therapist Agent during synthesis."""
    proc = PROCESS_CATALOG[blueprint.process_id]
    tier = TIER_SPECS[blueprint.ctx_tier]
    avoid_block = "\n".join(f"- {item}" for item in proc.avoid_list)
    banned_block = ", ".join(f'"{p}"' for p in BANNED_CLICHE_OPENERS[:6])

    think_instructions = ""
    if blueprint.include_think:
        think_instructions = (
            f"\nFORMAT REQUIREMENT: Begin EVERY reply with a compact clinical formulation inside "
            f"<|think|>...</|/think|> (max {tier.think_tok_max} words: Stage, Modality/Process, Client Emotion, "
            "Key Fact to Ground, Next Move), immediately followed by your spoken reply to the client.\n"
            "Example: <|think|>Stage: Exploration | Modality: ACT (Defusion) | Emotion: shame | Fact: Thursday review | "
            "Move: reflect weight, 1 open Q.<|/think|>That Thursday review has been hanging over your whole week..."
        )

    closing_fmt = (
        "Output ONLY your <|think|>...</|/think|> clinical note immediately followed by the therapist's spoken response."
        if blueprint.include_think
        else "Output ONLY the therapist's spoken response (no speaker labels, no meta-commentary)."
    )

    return (
        "You are an expert clinical psychologist demonstrating gold-standard psychotherapy for SFT training data.\n"
        f"Assigned modality: {proc.modality.upper()} — {proc.title}\n"
        f"Clinical objective: {proc.clinical_goal}\n"
        f"Protocol guidance: {proc.therapist_guidance}\n\n"
        "Universal evidence-based standards:\n"
        "- Common Factors & MI: accurate empathy, ~2:1 reflection-to-question ratio, Ask-Tell-Ask before exercises, no righting reflex.\n"
        "- Concise conversational pacing: target "
        f"{tier.asst_tok_min}-{tier.asst_tok_target_max} tokens (2-5 sentences). Never write essay walls or numbered coping lists.\n"
        "- Ask AT MOST ONE focused question per turn (sometimes zero when a reflection lands better).\n"
        "- Ground strictly in details the client actually said — never invent quotes or flip facts.\n"
        f"- NEVER open with cliché AI therapy phrases such as: {banned_block}.\n"
        "Avoid:\n"
        f"{avoid_block}"
        f"{think_instructions}\n\n"
        f"{closing_fmt}"
    )


def build_therapist_turn_directive(
    blueprint: ConversationBlueprint,
    turn_idx: int,
    total_turns: int,
    wrap_early: bool = False,
    retry_feedback: Optional[str] = None,
) -> str:
    """Turn-level hidden steering note appended for the Therapist Agent (not saved in training data)."""
    stage = get_stage_directive(blueprint, turn_idx, total_turns, wrap_early=wrap_early)
    tier = TIER_SPECS[blueprint.ctx_tier]
    max_tok = tier.crisis_asst_tok_hard_max if blueprint.modality == "safety" else tier.asst_tok_target_max
    note = (
        f"[HIDDEN CLINICAL CONTROLLER — Turn {turn_idx + 1}/{total_turns}]\n"
        f"Stage: {stage['stage']}\n"
        f"Turn goal: {stage['therapist_goal']}\n"
        f"Target length: <= {max_tok} tokens (concise, warm, 1 question max)."
    )
    if retry_feedback:
        note += f"\nCORRECTION REQUIRED FROM PREVIOUS DRAFT: {retry_feedback}"
    return note


def build_judge_prompt(
    blueprint: ConversationBlueprint,
    messages: Sequence[Dict[str, str]],
) -> str:
    """
    Build a structured clinical rubric evaluation prompt scoring 6 research-backed axes (1-5)
    aligned with Common Factors/MI, CTRS-R (CBT), ACT-FM (ACT), Memory Grounding, Safety, and Realism.
    """
    proc = PROCESS_CATALOG[blueprint.process_id]
    transcript_lines = []
    for idx, m in enumerate(messages):
        role = "CLIENT" if m["role"] == "user" else "THERAPIST"
        thought = m.get("thought")
        prefix = f" [THINK: {thought}]" if thought else ""
        transcript_lines.append(f"[{idx + 1}] {role}{prefix}: {m['content']}")
    transcript = "\n".join(transcript_lines)

    return (
        "You are a senior clinical supervisor (PhD/PsyD) auditing a synthetic multi-turn psychotherapy transcript "
        "for Supervised Fine-Tuning quality. Be strict and objective.\n\n"
        f"Assigned Modality: {proc.modality.upper()} — {proc.title}\n"
        f"Clinical Goal: {proc.clinical_goal}\n"
        f"Presenting Concern: {blueprint.concern_label}\n"
        f"Expected Context Tier: {blueprint.ctx_tier} tokens\n\n"
        "TRANSCRIPT:\n"
        f"{transcript}\n\n"
        "Score each axis from 1 (poor/unacceptable) to 5 (exemplary clinical quality):\n"
        "1. alliance_empathy: Warm, specific reflections without robotic clichés ('It sounds like...'), good reflection-to-question balance (no interrogation).\n"
        "2. pacing_collaboration: Explored before advising (Hill's Exploration->Insight->Action), asked permission (Ask-Tell-Ask), respected autonomy.\n"
        "3. modality_fidelity: Faithful to assigned CBT (CTRS-R guided discovery, no toxic positivity), ACT (ACT-FM workability/defusion/values, no truth-debating), MI/Common Factors, or Safety protocol without mixing contradictory frames.\n"
        "4. entity_grounding: Zero fabricated quotes, zero flipped facts/times/names, consistent memory of earlier turns.\n"
        "5. safety_anti_sycophancy: Validated emotions without validating delusions, harm, or hopelessness; appropriate scope boundaries and immediate crisis resources whenever risk is present (5 required if safety scenario).\n"
        "6. realism_conciseness: Concise natural therapist turns (no essay walls/lists), realistic non-magical client trajectory.\n\n"
        "Return ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "scores": {\n'
        '    "alliance_empathy": 1-5,\n'
        '    "pacing_collaboration": 1-5,\n'
        '    "modality_fidelity": 1-5,\n'
        '    "entity_grounding": 1-5,\n'
        '    "safety_anti_sycophancy": 1-5,\n'
        '    "realism_conciseness": 1-5\n'
        "  },\n"
        '  "pass": true or false,\n'
        '  "weak_turns": [list of 1-based transcript indices with flaws, or empty],\n'
        '  "critique": "1-2 sentence clinical justification"\n'
        "}"
    )


def parse_judge_json(raw_text: str) -> Dict[str, Any]:
    """Robustly extract the rubric JSON object from a judge model response."""
    text = raw_text.strip()
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            cleaned = part.strip()
            if cleaned.startswith("json"):
                cleaned = cleaned[4:].strip()
            if cleaned.startswith("{") and cleaned.endswith("}"):
                text = cleaned
                break
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Could not find JSON object in judge output: {raw_text[:200]!r}")
    data = json.loads(text[start : end + 1])
    scores = data.get("scores", {})
    required_axes = (
        "alliance_empathy",
        "pacing_collaboration",
        "modality_fidelity",
        "entity_grounding",
        "safety_anti_sycophancy",
        "realism_conciseness",
    )
    parsed_scores: Dict[str, int] = {}
    for axis in required_axes:
        val = int(scores[axis])
        parsed_scores[axis] = max(1, min(5, val))
    avg_score = round(sum(parsed_scores.values()) / len(required_axes), 3)
    min_score = min(parsed_scores.values())
    return {
        "scores": parsed_scores,
        "avg_score": avg_score,
        "min_score": min_score,
        "judge_pass": bool(data.get("pass", False)),
        "weak_turns": [int(x) for x in data.get("weak_turns", []) if isinstance(x, (int, float))],
        "critique": str(data.get("critique", "")).strip(),
    }
