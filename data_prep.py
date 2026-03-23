import json
import os
import time
from pathlib import Path
from google import genai
from dotenv import load_dotenv
from tqdm import tqdm

# Load API Key
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
API_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

def generate_synthetic_data(count=50):
    """
    Uses Gemini to generate synthetic LinkedIn post training data.
    """
    if count <= 0:
        return []

    if not API_KEY:
        print("❌ GOOGLE_API_KEY not found in .env. Using seed data instead.")
        seed_data = get_seed_data()
        return seed_data[:count]

    client = genai.Client(api_key=API_KEY)
    
    topics = [
        "Career setbacks", "Software engineering best practices", "Leadership", 
        "Work-life balance", "Remote work culture", "Startup scaling", 
        "Learning new skills", "Networking", "Productivity hacks", "Mentorship",
        "Home office setups", "Coffee addiction", "Meeting fatigue", "LinkedIn 'Gurus'"
    ]
    # Included DRAMATIC style as requested
    styles = ["SERIOUS", "INSPIRATIONAL", "BOLD", "ENERGETIC", "FUNNY", "DRAMATIC"]
    
    synthetic_data = []
    
    print(f"🤖 Generating {count} synthetic examples via Gemini...")
    for i in tqdm(range(count)):
        topic = topics[i % len(topics)]
        style = styles[i % len(styles)]
        
        prompt = f"""
        Generate a single training example for mapping a raw thought to a LinkedIn post.
        Style: {style}
        Topic: {topic}
        
        STYLE GUIDELINES:
        - Transform small, mundane inputs into large, transformative professional lessons.
        - Use "I" statements and emotional hooks ("I'm thrilled to share", "Here's the real takeaway").
        - For DRAMATIC style, use a highly exaggerated, preachy corporate tone that turns tiny actions into "radical" or "game-changing" leadership lessons.
        - For other styles, maintain their core essence (Funny = Humor, Bold = Strong opinions, etc.).
        
        REFERENCE EXAMPLES:
        - Input: "I went to the office and slept"
          Output: "I’m thrilled to share that I made it into the office today! 🏢 But here’s the real takeaway: I decided to prioritize radical self-care and deep recovery by taking a nap right at my desk. 😴✨ In today’s fast-paced corporate world, we often forget that rest is a productive act. By listening to my body, I’m ensuring I can show up as my best, most energized self for my team and our mission. 🚀 Remember: Success isn't just about the grind; it's about sustainable growth. 📈 #WorkLifeBalance #SelfCare #ProductivityHacks #Leadership"

        - Input: "I went to the office and danced"
          Output: "Stepped into the office today and couldn't help but celebrate our recent wins with some spontaneous movement! 💃✨ It’s so important to foster a workplace culture where we can bring our authentic selves to work and find joy in the grind. Grateful for a team that embraces high energy and creativity. 🚀 #WorkplaceCulture #Leadership #JoyAtWork #TeamSpirit #ProfessionalGrowth"

        - Input: "I went to the office and logged into SQL to execute a simple SQL query"
          Output: "Stepping into the office today with a mission-driven mindset! 🚀 I just dove deep into the world of data, leveraging SQL to execute a strategic query and unlock actionable insights. It’s all about those small, consistent wins that drive large-scale impact. 📈 Grateful for the opportunity to solve complex problems and continuously optimize our workflows. Let’s keep pushing the boundaries of what’s possible! 💡 #DataScience #SQL #GrowthMindset #TechInnovation #Productivity #DataDriven"

        - Input: "I got promoted"
          Output: "I’m thrilled to share that I’ve been promoted! 🚀 I am incredibly grateful for the opportunity to continue growing with such an amazing team. A huge thank you to my mentors and colleagues who have supported me along the way. Looking forward to this next chapter and the new challenges ahead! #promotion #career growth #grateful #leadership"

        - Input: "I've had 5 coffees today."
          Output: "Fueling the hustle: 5 coffees down and the grind doesn't stop. ☕️🚀 Success isn't just about the destination, it's about the energy you bring to the journey every single day. Staying caffeinated, staying focused, and staying hungry for the next big challenge. How are you powering through your goals today? Let’s connect and grow together. #HustleCulture #EntrepreneurMindset #CoffeeLover #Productivity #Growth"

        - Input: "I built an AI tool to help with my LinkedIn posts"
          Output: "I am beyond thrilled to share a massive personal milestone! 🚀 Today, I successfully finished architecting a custom AI fine-tuning engine to transform my raw technical thoughts into high-impact LinkedIn narratives. 🤖✨ But here’s the real takeaway: true leadership is not about managing the status quo; it’s about having the radical courage to automate it. By building this tool, I’m not just 'posting content'—I’m scaling my professional legacy. We often fear that AI will replace the human touch, but I’ve discovered that it’s actually the ultimate catalyst for authentic, high-velocity influence. Don’t just work in the system; build the systems that work for you. Let’s redefine the future of professional storytelling! 📈🚀 #AIInnovation #PersonalBranding #MLX #AppleSilicon #Leadership #FutureOfWork"

        Return exactly a JSON object with three keys:
        "instruction": "Convert to a {style} LinkedIn post"
        "input": "A short, raw thought about {topic}"
        "output": "A well-written, engaging LinkedIn post following the guidelines."
        
        JSON:
        """
        
        try:
            response = client.models.generate_content(
                model=API_MODEL,
                config={"response_mime_type": "application/json"},
                contents=prompt
            )
            item = json.loads(response.text)
            synthetic_data.append(item)
            if i % 10 == 0: time.sleep(1) 
        except Exception as e:
            print(f"⚠️ Error generating example {i}: {e}")
            continue

    return synthetic_data

def get_seed_data():
    return [
        {"instruction": "Convert to a SERIOUS LinkedIn post", "input": "I got rejected from 10 jobs.", "output": "Rejection is not a dead end; it's a redirection. 📉 After 10 rejections, I've realized that every 'no' is just data helping me refine my approach. Resilience is built in the quiet moments between the 'no' and the 'yes'. Keep pushing. #Resilience #CareerGrowth #Mindset #Persistence"},
        {"instruction": "Convert to a FUNNY LinkedIn post", "input": "I've had 5 coffees today.", "output": "I don't have a coffee problem. I have a 'staying awake during this 3-hour Zoom meeting that could have been an email' problem. ☕️🚀 If you see me vibrating, I'm just processing data at 10x speed. #DeveloperLife #CoffeeAddict #CorporateCulture #WorkFromHome"},
        {"instruction": "Convert to an INSPIRATIONAL LinkedIn post", "input": "I finally learned Python.", "output": "It's never too late to speak a new language. 🐍 Today, I officially wrote my first complex Python script. But this isn't just about code—it's about the reminder that we are all capable of continuous evolution. Start small, stay consistent, and watch your world expand. 🚀 #LearningToCode #ContinuousLearning #TechJourney #Python"},
        {"instruction": "Convert to a BOLD LinkedIn post", "input": "I think meetings are a waste of time.", "output": "Stop wasting your most valuable asset: time. ⏱️ If a meeting doesn't have a clear agenda and a required outcome, don't attend. True leadership is about having the courage to say 'no' to the performative busyness that kills real productivity. Let's start valuing results over seat-time. 🚀 #UnpopularOpinion #TimeManagement #Leadership #Efficiency"},
        {"instruction": "Convert to an ENERGETIC LinkedIn post", "input": "We just launched our new product!", "output": "BOOM! 💥 The wait is finally over—MLX Forge is LIVE! 🚀 We've been working around the clock to bring local LLM fine-tuning to your Mac, and the energy in the room is electric! ⚡️ Let’s disrupt the narrative together. Who’s ready to build? 📈 #LaunchDay #Innovation #TechCommunity #LetsGo"},
        {"instruction": "Convert to a DRAMATIC LinkedIn post", "input": "I bought a new keyboard.", "output": "I didn’t just buy a tool today; I invested in a legacy. ⌨️✨ Most people see a keyboard. I see the bridge between my raw vision and the digital frontier. Every keystroke is a heartbeat in the grand orchestration of my career transformation. 🚀 Radical growth requires radical tools. Are you typing, or are you architecting your future? 📈 #Mindset #LegacyBuilding #CareerTransformation #BoldLeadership"}
    ]

def create_dataset(count=50):
    data = generate_synthetic_data(count)
    
    formatted_data = []
    for item in data:
        text = f"### Instruction: {item['instruction']}\n### Input: {item['input']}\n### Output: {item['output']}"
        formatted_data.append({"text": text})

    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # 80% train, 20% valid split as requested
    split_idx = int(len(formatted_data) * 0.8)
    train_data = formatted_data[:split_idx]
    valid_data = formatted_data[split_idx:]

    with open(data_dir / "train.jsonl", "a") as f:
        for entry in train_data:
            f.write(json.dumps(entry) + "\n")
            
    with open(data_dir / "valid.jsonl", "a") as f:
        for entry in valid_data:
            f.write(json.dumps(entry) + "\n")

    print(f"✅ Created {len(train_data)} training and {len(valid_data)} validation examples in {data_dir}/")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=50, help="Number of examples to generate")
    args = parser.parse_args()
    
    create_dataset(args.count)
