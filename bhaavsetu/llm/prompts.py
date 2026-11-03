"""Prompts and text pools for the stage-2 (LLM) experiments.

Every utterance here is *lexically ambiguous*: the words alone don't say how the speaker feels,
so the right reply depends on the delivery. Pairing these texts with z from real CREMA-D
deliveries gives the "synthetic emotional dialogue" set of the proposal (Milestone 3). Since z is
trained to carry *how* and not *what*, pairing any z with any text is consistent.

Splits: train texts are used to fit g_psi; held-out texts (and held-out CREMA-D sentences) are
used only in the conflict-set evaluation.
"""

SYSTEM_PROMPT = (
    "You are a friendly real-time voice assistant with a talking-avatar face. Keep answers short "
    "and conversational (1-3 sentences): they are spoken aloud and lip-synced by an avatar. Never "
    "use markdown, lists or URLs."
)

# How the privileged teacher is told about the delivery (and the wording of the tag baselines).
EMOTION_CUE = {
    "angry": "angry and irritated",
    "disgust": "disgusted and fed up",
    "fear": "anxious and scared",
    "happy": "happy and excited",
    "neutral": "calm and neutral",
    "sad": "sad and low",
}

TEACHER_SYSTEM = SYSTEM_PROMPT + (
    " You can hear the user's tone of voice, which is described in brackets before their words. "
    "Respond to both what they said and how they said it, the way an emotionally intelligent "
    "friend would. Don't quote the bracketed description back to them. Only write the words you "
    "say out loud: no stage directions, actions or expressions in asterisks or parentheses."
)

_STAGE = None


def strip_stage_directions(text):
    """Drop '*leans in*' / '(laughs)' style directions that a TTS would read aloud."""
    import re

    global _STAGE
    if _STAGE is None:
        _STAGE = re.compile(r"\*[^*]{0,80}\*|\([^()]{0,80}\)|\[[^\[\]]{0,80}\]")
    return " ".join(_STAGE.sub(" ", text).split()).strip()


def tag_text(text, emotion):
    """The discrete-tag channel ('[user sounds X]') used by the teacher and the tag baselines."""
    return f"[The user sounds {EMOTION_CUE[emotion]}.] {text}"


SOFT_PROMPT_MARKER = "[Delivery cues:"  # soft prompts are spliced in right after this marker

CREMAD_TRAIN_SENTS = ("IEO", "IOM", "TAI", "MTI", "IWL", "DFA", "ITS", "TSI", "WSI")
CREMAD_HELDOUT_SENTS = ("TIE", "IWW", "ITH")

EXTRA_TEXTS = [
    "Another meeting got added for tomorrow.",
    "My manager scheduled a call at nine tonight.",
    "My mom is coming to stay with us for a month.",
    "The exam results come out tomorrow morning.",
    "The power went off again.",
    "I got a call from the bank today.",
    "They moved my flight to six in the morning.",
    "My brother is getting married next month.",
    "The landlord wants to talk to me.",
    "I have to present in front of the whole team.",
    "My phone screen cracked.",
    "We're having guests over for dinner.",
    "The doctor called with my reports.",
    "I didn't get the promotion this year.",
    "The project deadline got moved up.",
    "I'm moving to Bangalore next week.",
    "My best friend is visiting this weekend.",
    "The traffic took two hours today.",
    "I finally finished the assignment.",
    "They cancelled the train.",
    "My parents found out.",
    "I start the new job on Monday.",
    "The delivery got delayed again.",
    "I have to redo the whole report.",
    "We lost the match yesterday.",
    "My daughter took her first steps.",
    "The interviewer said they'll get back to me.",
    "I'm working this Diwali.",
    "The water supply is off till evening.",
    "I've been put on the night shift.",
    "My visa appointment is next Thursday.",
    "The client wants another revision.",
    "I ran into my ex at the mall.",
    "My cousin is coming from Delhi.",
    "We're shifting to a new office.",
    "I think the bike needs servicing again.",
    "They raised the rent.",
    "I'm going to be an uncle.",
    "The wedding is in three days.",
    "My laptop just restarted on its own.",
    "I have a dentist appointment today.",
    "The neighbours are renovating again.",
    "My grandmother is in the hospital.",
    "I got selected for the course.",
    "The cab driver cancelled on me.",
    "I have to cook for twenty people.",
    "We're going to Goa next month.",
    "My team lead is leaving the company.",
    "The fridge stopped working.",
    "I said yes.",
    "The bill came today.",
    "They called me for a second round.",
    "I forgot my wallet at home.",
    "My sister got into the college.",
    "I have to wake up at five tomorrow.",
    "It's raining again.",
    "The software update deleted my notes.",
    "My son has his board exams this week.",
    "I've been asked to lead the new project.",
    "The car made that noise again.",
    "My friend didn't show up.",
    "I'm meeting her parents tonight.",
    "The vacation got cancelled.",
    "I'm getting a puppy.",
    "The salary got credited late again.",
    "My boss replied to my email.",
    "We have a family function on Sunday.",
    "I finally got the keys to the flat.",
    "The hospital called back.",
    "I have to repeat the semester.",
    "Somebody scratched my car.",
    "I'm going on stage in ten minutes.",
    "My application got rejected.",
    "They changed the plan at the last minute.",
    "I'll be working from home all week.",
    "My old school friend called me.",
    "The power bill doubled this month.",
    "I just got back from the interview.",
    "The kids are home for the holidays.",
    "I've been waiting here for an hour.",
    "My flight lands at midnight.",
    "I passed the driving test.",
    "They want me to relocate.",
    "The internet is down again.",
    "I have to give a speech at the wedding.",
    "My aunt is coming to stay with us.",
    "I've been invited to the reunion.",
    "The match is tonight.",
    "My knee is acting up again.",
    "I got a parking ticket.",
    "We're expecting a baby.",
    "I've been thinking about quitting.",
    "They approved my leave.",
    "The doctor wants to run more tests.",
    "I'm the one presenting tomorrow.",
    "The package finally arrived.",
    "My roommate is moving out.",
    "I have three deadlines this week.",
    "They gave the role to someone else.",
    "Today was my last day at work.",
]
N_HELDOUT_EXTRA = 20  # the last 20 extra texts are held out from g_psi training


def text_pool(split):
    """Return [(text_id, text)] for 'train' or 'heldout'."""
    from scripts.cremad_manifest import SENTENCES as CREMAD_TEXT

    assert split in ("train", "heldout")
    sents = CREMAD_TRAIN_SENTS if split == "train" else CREMAD_HELDOUT_SENTS
    n = len(EXTRA_TEXTS) - N_HELDOUT_EXTRA
    extra = list(enumerate(EXTRA_TEXTS))
    extra = extra[:n] if split == "train" else extra[n:]
    return [(f"cremad_{s}", CREMAD_TEXT[s]) for s in sents] + [(f"x{i:03d}", t) for i, t in extra]
