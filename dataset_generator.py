import pandas as pd
import numpy as np
import random
import os

# Create a small synthetic dataset so the pipeline runs out-of-the-box
# Real applications should replace this with the actual CSV dataset.

def generate_dataset(num_samples=1000):
    np.random.seed(42)
    random.seed(42)
    
    clickbait_titles = [
        "You won't believe what happened next!",
        "10 SECRETS they don't want you to know...",
        "SHOCKING truth about the new update",
        "I tried this for 30 days and THIS happened",
        "The most INSANE thing caught on camera!!",
        "Do not watch this at 3 AM...",
        "We broke the rules and got BANNED"
    ]
    
    non_clickbait_titles = [
        "Introduction to Python Programming Tutorial",
        "How to bake a chocolate cake from scratch",
        "Review of the new iPhone 15 Pro",
        "Understanding Quantum Computing Basics",
        "World War 2 Documentary - Part 1",
        "Daily Vlog: A walk in the park",
        "Fixing a leaky faucet: Step-by-step guide"
    ]
    
    data = []
    
    for _ in range(num_samples):
        is_clickbait = random.choice([0, 1])
        
        if is_clickbait:
            title = random.choice(clickbait_titles) + " " + "".join(random.choices("!? ", k=3))
            views = int(np.random.lognormal(mean=12, sigma=2))
            likes = int(views * random.uniform(0.01, 0.05))
            dislikes = int(likes * random.uniform(0.1, 1.5))
            comments = int(views * random.uniform(0.001, 0.01))
            subs = int(np.random.lognormal(mean=10, sigma=1.5))
            description = "Smash that subscribe button! " * 3
            ocr = random.choice(["SHOCKING", "OMG", "100%", "GONE WRONG", ""])
        else:
            title = random.choice(non_clickbait_titles)
            views = int(np.random.lognormal(mean=10, sigma=1.5))
            likes = int(views * random.uniform(0.05, 0.1))
            dislikes = int(likes * random.uniform(0.01, 0.1))
            comments = int(views * random.uniform(0.01, 0.05))
            subs = int(np.random.lognormal(mean=11, sigma=1.2))
            description = "In this video we discuss " + title
            ocr = random.choice(["Part 1", "Tutorial", "Review", ""])
            
        data.append({
            'title': title,
            'description': description,
            'views': views,
            'likes': likes,
            'dislikes': dislikes,
            'comments': comments,
            'subs': subs,
            'ocr_text': ocr,
            'label': is_clickbait
        })
        
    df = pd.DataFrame(data)
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/synthetic_dataset.csv', index=False)
    print(f"Generated {num_samples} samples in data/synthetic_dataset.csv")

if __name__ == "__main__":
    generate_dataset()
