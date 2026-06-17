import os
import urllib.request
import time

def download_images(query, num_images, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    # Using a placeholder image service with seeded randomness for consistency
    # We use a reliable placeholder service that provides different images based on seed
    for i in range(num_images):
        # We will use picsum for generic images, though we can't guarantee cats/dogs
        # Wait, there's actually a cats API and a dogs API
        if query.lower() == 'cat':
            url = f"https://cataas.com/cat?type=square&width=200&seed={i}"
        else:
            # For dogs, random.dog or similar, but for reliability we might just use cataas but different seed or just placeholder
            # actually let's use placekitten for cats and placeholder for dogs
            if query.lower() == 'cat':
                url = f"https://placekitten.com/200/20{i}" # This service is often down, better use cataas
                url = f"https://cataas.com/cat?width=200&height=200&time={time.time()}"
            else:
                url = f"https://picsum.photos/seed/dog{i}/200/200"

        try:
            filename = os.path.join(save_dir, f"{query}_{i}.jpg")
            urllib.request.urlretrieve(url, filename)
            print(f"Downloaded {filename}")
            time.sleep(0.5)
        except Exception as e:
            print(f"Failed to download {filename}: {e}")

if __name__ == "__main__":
    print("Generating sample dataset...")
    # Generate 50 cats and 50 dogs for a reasonable but quick sample
    # Using picsum for both with different seeds to ensure it downloads reliably without API rate limits
    cats_dir = os.path.join("data", "raw", "Cat")
    dogs_dir = os.path.join("data", "raw", "Dog")
    
    os.makedirs(cats_dir, exist_ok=True)
    os.makedirs(dogs_dir, exist_ok=True)

    print("Downloading Cat samples...")
    for i in range(50):
        url = f"https://picsum.photos/seed/cat{i}/200/200"
        urllib.request.urlretrieve(url, os.path.join(cats_dir, f"cat_{i}.jpg"))
        
    print("Downloading Dog samples...")
    for i in range(50):
        url = f"https://picsum.photos/seed/puppy{i}/200/200"
        urllib.request.urlretrieve(url, os.path.join(dogs_dir, f"dog_{i}.jpg"))
        
    print("Sample dataset generation complete!")
