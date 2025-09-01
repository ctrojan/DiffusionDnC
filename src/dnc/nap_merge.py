#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import jax
import jax.numpy as jnp
import numpy as np
from tqdm import trange

from flax import linen as nn
import optax
import tensorflow as tf

#

class scale_net(nn.Module):
    depth: int
    width: int
    out_dim: int

    @nn.compact
    def __call__(self, x):
        for layer in range(self.depth):
            x = nn.Dense(self.width)(x)
            x = nn.activation.relu(x)
            
        x = nn.Dense(self.out_dim)(x)

        return nn.activation.tanh(x)
    
    
class shift_net(nn.Module):
    depth: int
    width: int
    out_dim: int

    @nn.compact
    def __call__(self, x):
        for layer in range(self.depth):
            x = nn.Dense(self.width)(x)
            x = nn.activation.relu(x)
            
        x = nn.Dense(self.out_dim)(x)

        return x
    

class nvp_layer(nn.Module):
    depth: int
    width: int
    out_dim: int
     
    @nn.compact
    def __call__(self, x_in):
        shift = shift_net(self.depth, self.width, self.out_dim)(x_in)
        scale = scale_net(self.depth, self.width, self.out_dim)(x_in)
    
        return shift, scale
    
    def forward(self, params, z_i, z_ic):
        shift, scale = self.apply(params, z_i)    
        return z_ic*jnp.exp(scale) + shift
    
    def inverse(self, params, x_i, x_ic):
        shift, scale = self.apply(params, x_i)        
        return (x_ic - shift)*jnp.exp(-scale), scale


class NAPModel():
    def __init__(self, depth, width, num_blocks, dim, init_rng, lr=1e-4):
        self.depth = depth
        self.width = width
        self.dim = dim
        indices = jnp.arange(dim//2)
        mask = jnp.zeros((dim), dtype=bool)
        mask = mask.at[indices].set(True)
        
        self.layers = []
        self.masks = []
        self.unmasks = []
        for _ in range(num_blocks):
            self.layers.append(nvp_layer(depth, width, jnp.sum(jnp.logical_not(mask))))
            self.masks.append(mask)
            self.unmasks.append(jnp.logical_not(mask))
            self.layers.append(nvp_layer(depth, width, jnp.sum(mask)))
            self.masks.append(jnp.logical_not(mask))
            self.unmasks.append(mask)

            
        self.n_layers = len(self.layers)
        
        init_rng = jax.random.split(init_rng, 2*num_blocks)
        self.params = [ self.layers[i].init(init_rng[i], jnp.zeros((32, dim))[:,self.masks[i]]) for i in range(self.n_layers)]
        
        self.optimizer = optax.adam(lr)        
        self.opt_state = self.optimizer.init(self.params)
    
    
    def base_log_prob(self, x):
        return jnp.sum(jax.vmap(jax.scipy.stats.norm.logpdf)(x), axis=-1)
    
    
    def forward(self, z):
        for params, layer, mask in zip(self.params, self.layers, self.masks):
            z = z.at[:, jnp.logical_not(mask)].set( layer.forward(params, z[:, mask], z[:, jnp.logical_not(mask)]) )
        return z
    
    
    def sample(self, rng, n):
        z = jax.random.normal(rng, (n,self.dim))
        return self.forward(z)
    
    
    def log_prob(self, params, x):
        l = np.zeros((x.shape[0],))
        for i in reversed(range(self.n_layers)):
            y, scale = self.layers[i].inverse(params[i], x[:, self.masks[i]], x[:, self.unmasks[i]])
            x = x.at[:, self.unmasks[i]].set(y)
            l -= jnp.sum(scale, axis=-1)
        
        l += self.base_log_prob(x)
        
        return l
    
    
    def generate_log_prob_fn(self):
            return jax.jit(lambda x: self.log_prob(self.params, x))
    
    
    def train(self, samples, epochs, batch_size=32):        
    
        n_batches = samples.shape[0] // batch_size
        dataset = tf.data.Dataset.from_tensor_slices(samples).shuffle(1024).batch(batch_size, drop_remainder=True)
        
        
        def loss(params, batch):
            return -jnp.mean(self.log_prob(params, batch))
        
        @jax.jit
        def update_step(params, batch, opt_state):
            val, grads = jax.value_and_grad(loss, has_aux=False)(params, jnp.array(batch))
            updates, opt_state = self.optimizer.update(grads, opt_state)
            params = optax.apply_updates(params, updates)
            return val, params, opt_state
        
        mean_losses = []
        for i in (pbar := trange(epochs)):
        
            total_loss = 0.            
            for batch in dataset.as_numpy_iterator():
                loss_eval, self.params, self.opt_state = update_step(self.params, batch, self.opt_state)
                total_loss += loss_eval
                
            mean_loss = total_loss/n_batches
            mean_losses.append(mean_loss)
            pbar.set_postfix({"Loss":"{:.2f} ".format(mean_loss)})
                
        return mean_losses    
        

def sample_NAP_SIR(rng, n, models, shift=None, scale=None):
    M = len(models)
    p_hat = [model.generate_log_prob_fn() for model in models]
        
    if shift is not None and scale is not None:
        @jax.jit
        def potential_prod(x): 
            return sum([ p_hat[i]((x-shift[i])@scale[i]) for i in range(M)])
    else:
        @jax.jit
        def potential_prod(x): 
            return sum([ p_hat[i](x) for i in range(M)])
    
    n_j = n//M
    t_j = n_j*4
    samples = []
    
    rng, proposal_rng = jax.random.split(rng)
    proposal_rng = jax.random.split(proposal_rng, M)
    resample_rng = jax.random.split(rng, M)
    for j in range(M):
        theta = models[j].sample(proposal_rng[j], t_j)
        
        w = - p_hat[j](theta)
        
        if shift is not None and scale is not None:
            theta = theta@jnp.linalg.inv(scale[j]) + shift[j]
        
        w += potential_prod(theta) 
        w -= jax.scipy.special.logsumexp(w)
        idx = jax.random.choice(resample_rng[j], jnp.arange(t_j), (n_j,), replace=True, p=jnp.exp(w))
        samples.append(theta[idx])
    
    return jnp.concatenate(samples)
