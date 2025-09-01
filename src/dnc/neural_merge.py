import jax
import functools
import jax.numpy as jnp
from tqdm import trange
import blackjax

from flax import linen as nn
import optax
import tensorflow as tf
from dnc.transform_merges import matsqrt
###############################################################################

class EnergyResMLP(nn.Module):
    num_blocks: int
    width: int
    out_dim: int

    @nn.compact
    def __call__(self, x_in):
        # x: array shape (batch,dim)      
        x = x_in 
        x = nn.Dense(self.width)(x)
        x = nn.activation.swish(x)
        
        for block in range(self.num_blocks):
            x_r = x
            x = nn.Dense(self.width)(x)
            x = nn.activation.swish(x)
            x = nn.Dense(self.width)(x)
            x = nn.activation.swish(x) 
            x += x_r
            
        x = nn.Dense(self.out_dim)(x)
              
        return -jnp.linalg.norm(x - x_in, axis=1)**2 / 2


class ScoreFunction():
    def __init__(self, potential):
        self.potential = potential

    @functools.partial(jax.vmap, in_axes=(None, None, 0))
    @functools.partial(jax.grad, argnums=2)    
    def __call__(self, params, x):
        # overall: input is (n,d)
        # apply receives (d,)
        # potential net requires (n,d) ie (1,d)
        return self.potential.apply(params, x.reshape(1, x.shape[0])).reshape(())
    
   
class EBModel(nn.Module):
    
    def __init__(self, depth, width, out_dim, lr, rng):   
            
        self.potential = EnergyResMLP(depth, width, out_dim) # depth is number of blocks. One block = 2 layers and a skip connection.
        self.score = ScoreFunction(self.potential)
        self.dim = out_dim        
        self.params = self.potential.init(rng, jnp.zeros((32, self.dim)))
        
        self.optimizer = optax.adam(lr) 
        
        self.opt_state = self.optimizer.init(self.params)        
        
    def train_MSE(self, samples, evals, epochs, batch_size=32):
        
        n_batches = samples.shape[0] // batch_size
        dataset = tf.data.Dataset.from_tensor_slices((samples, evals)).shuffle(1024).batch(batch_size, drop_remainder=True)
        
        
        def loss(params, batch):
            x = batch[0]
            p = batch[1]
            return jnp.mean( (self.score(params, x) - p )**2 )
        
        @jax.jit
        def update_step(params, batch, opt_state):
            val, grads = jax.value_and_grad(loss, has_aux=False)(params, batch)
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
    

    def __call__(self, x):
        return self.model(x)     
