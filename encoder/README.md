Okay so I'm about to hop in the shower and have no desire to write a full README. Luckily, I took notes on my #progress channel on Discord about this project as it was going on so I will simply paste my messages from there into here:

``` 12/5/26 1:30 AM
been working on the vision autoencoder. This is the first epoch of 10
```

``` 12/5/26 8:36 PM
After 6/10 Epochs, it looks like this. Very little improvement. This likely means that I will have to increase the latent dimention from 1024 to something bigger
```

``` 12/5/26 8:42 PM
If you're having trouble seeing the difference, me too! So here is the same comparison of images with epoch 1
```

``` 12/7/26 1:08 AM
I've hit the edge of what I can do with this exact training setup so I have to change something if I want it to be better. My current thinking is that the reason the images are so blurry is because the loss function I'm using is a very common one called Mean Squared Error (MSE). The way MSE works is you take the average of the output and subtract the average of the input and then square the result so it's not negative. Now, this is a really common way to measure loss in machine learning, however for images it can a blurrier image seem better to the model than I'd want because the average of an image is always very blurry. If I want to make the images sharper, I have to swap out the loss function for something better. 

My previous theory that the latent dimension (the size of the encoding) was simply too small was proven incorrect when I bumped up the latent dimension from 1024 to 4096 and it produced almost identical outputs. This clearly implies that the latent dimension was not the bottleneck on quality that I had assumed. I have since lowered my autoencoder back down to 1024 because it is smaller and faster to run. The reason that speed matters so much here is because this autoencoder will need to encode images in real time before the actual model can make a decision. It is effectively the "eyes" or "optic nerve" of the model as it takes in raw image data and turns it into an encoding the rest of the model can use. And the entire model must run in under 50ms as Minecraft runs at 20 ticks per second.
```

``` 12/7/26 1:09 AM
Above is the 10th and final output of the autoencoder with a latent dimension of 4096. Since it is no better than the previous, it is being discarded
```

``` 12/7/26 1:22 AM
To fix the issue with MSE, I have continued training with a loss function called Learned Perceptual Image Patch Similarity (LPIPS). I'm not entirely sure of the details of this loss function other than that it is a neural network. My understanding of it is that rather than comparing pixel-by-pixel differences like MSE, it uses learned observations from large neural networks to judge visual differences. Supposedly it does some magic with feature extraction and comparison but I don't really understand it and I'm using it because it was recommended to me by someone with experience in autoencoders. So far, we are on epoch 3 of 10 and it's produced some promising results! Attached are the usual comparison between original and reconstructed images but also, there's a row of images that are completely fabricated. I made these generated images by simply passing 1024 random (sampled from a distribution of real) numbers. They are a glimpse into Minecraft worlds that do not exist. If this concept seems fun to you, maybe I'll throw it up on my website.
```

``` 12/7/26 10:16 PM
This is the final version of the autoencoder for me. It's accurate enough to serve as a real set of eyes for the model. attached are a demonstration of its reconstruction abilities, the final loss graph for this version, and a view of minecraft worlds that do not exist through its eyes
```

Because of how README's work, I can't attach the images but you get the picture.