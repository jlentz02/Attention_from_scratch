## Documentation of Experiments
# Basic Multi-head Transformer
    My first model in this project is a 2 block transformer model and a linear input and linear output layer. 
    Each transformer layer has a multi-head attention layer and a feed-forward layer that combine to make one block.

    For my first batch of experiments I am using the MNIST data set because of its simplicity and fast training times.
    To facilitate transforming the 28 x 28 image into tokens, I have prepended a "tokenizer" that transforms each image
    into a list of k x k patches where k = 28/patch_size. These tokens are then fed into the first linear linear of the model.
    I am training the model, not to predict the next token, but to predict the label of the image. This is facilitated by
    using a CLS token.

    So far, I have observed that this is probably not a great use case for a transformer model. I say this because using
    fewer tokens has resulted in better model performance. In particular, setting patch_size = 14 (resulting in 4 tokens)
    has resulted in the best predictive performance. However, you could argue this makes the most sense. If we chose 
    patch_size = 4 (yielding 49 tokens), what does each patch capture? A few pixels of a curve? Most of them will 
    simply see empty space. This limits the capability of the model to generalize patterns of pixels across disparate 
    images. 

    While it is not really the point of this project (that would be learning about attention, its variants, and use cases),
    I will still include some results of the models runs. 

| model_dim | patch_size | heads | optimizer | lr   | batch_size | epochs | train accuracy | test accuracy | comments |
|-----------|------------|-------|-----------|------|------------|--------|----------------|---------------|----------| 
| 64        | 14         | 8     | adam      | 1e-3 | 32         | 50     | 99.3%          | 96.8%         |          |
| 128       | 14         | 8     | adam      | 1e-3 | 32         | 50     | 98.6%          | 97.3%         |          |
| 64        | 14         | 8     | adamW     | 1e-2 | 32         | 50     | 95.4%          | 95.1%         |big lr bad|
| 64        | 14         | 8     | adamW     | 1e-3 | 32         | 50     | 99.4%          | 97.5%         |          |


# Time series data
    From the outside, it seems that transformers should thrive in environments with sequential, non-independent data. 
    The obvious use case is language since it is has deep, learnable interdependencies and there is a lot of it. 
    Another paradigm that has these properties is time series data. A common abstaction of time series that is that
    each step is distributed according to some scaled Brownian Motion. This is a very useful abstraction, especially
    if one wishes to derive mathematic guarantees or compute expectations, but is far from observed reality. In real data
    we observe things like seasonality, changing modes, and predictable spikes. But, this interdependency between 
    disparate parts of the sequence should make transformers well suited for making predictions on time series data.
    The other big reason, and the reason I am interested in it, is that I can quickly generate large amounts of synthetic
    data, easily run experiments, and see how the model may generalize to unseen data. It will be useful, later, to pull
    a real data set.

    To start, I plan on generating some sine waves with identical periods, but differing amplitudes. The question will be
    can a model trained on, say alpha in [1,2] generalize to alpha = 3? Maybe. 

# Optimizer - 12/3/2026
    I was reading up on the muon optimizer and its performance improvements for optimizer internal model weights and I want to try incorporating it into the model I already have built to see what happens. I believe you can subdivide 
    the model parameters and assign different optimizers to different subsets. However, to start, I will just blanket assign muon to all parameters. Actually, according to the pytorch documentation, muon is only usable on 2d layers. This, of course, makes perfect sense. Under what notion could we orthonormalize a single vector? As such, I will follow the guidance of the pytorch documentation and assign all 2d parameters to muon, and the remaining ones to Adam. 
    After running a test and discussing the results with a LLM, it seems that there is no free lunch. Indeed, Muon + AdamW resulted in a significant improvement of epoch to epoch loss, however each epoch took significantly longer. Qualitatively speaking, each epoch was about 3 times as performant relative to AdamW alone, but took about 3 times as long to run. It seems that Muon is a better choice for significantly larger models where the time to compute the matrix orthogonalization is smaller relative to the cost of doing a forward pass through the model. For my small, experimental models, this benefit is not realized. 



