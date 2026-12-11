import warnings
warnings.simplefilter("ignore")

import torch
import torch.nn as nn
import torch.optim as optim

class LearnableParams(nn.Module):
    """A neural network module that generates bounded parameters"""
    def __init__(self, num_params, device='cpu'):
        super().__init__()
        self.device = device
        self.num_params = num_params
        self.learnable_params = nn.Parameter(torch.rand(num_params, device=self.device))
        self.min_values = torch.tensor(2.0, device=self.device)
        self.max_values = torch.tensor(3.5, device=self.device)
        self.sigmoid = nn.Sigmoid()
        self.softmax = nn.Softmax()

    def forward(self):
        out = self.learnable_params
        # Bound output between min_values and max_values
        out = self.min_values + (self.max_values - self.min_values) * self.sigmoid(out)
        return out


def execute(runner, n_steps=5):
    """Execute simulation and compute loss"""
    runner.step(n_steps)
    labels = runner.state_trajectory[-1][-1]['environment']['daily_infected']
    return labels.sum()


def optimize_internal_params():
    # Execute simulation and compute gradients
    loss = execute(runner)
    loss.backward()
    
    # Get gradients of learnable parameters
    learn_params_grad = [(name, param, param.grad) 
                        for (name, param) in runner.named_parameters()]
    return learn_params_grad

def optimize_external_params():
    # Create external parameters
    external_params = nn.Parameter(
        torch.tensor([2.7, 3.8, 4.6], requires_grad=True)[:, None]
    )
    
    # Set parameters in the runner
    learnable_params = runner.named_parameters()
    params_dict = {next(iter(learnable_params))[0]: external_params}
    runner._set_parameters(params_dict)
    
    # Execute and compute gradients
    loss = execute(runner)
    loss.backward()
    return external_params.grad

def optimize_with_generator():
    # Create generator model
    learn_model = LearnableParams(3)
    params = learn_model()[:, None]
    
    # Execute and compute gradients
    loss = execute(runner)
    loss.backward()
    
    # Get gradients of generator parameters
    learn_params_grad = [(param, param.grad) 
                        for (name, param) in learn_model.named_parameters()]
    return learn_params_grad


def setup_calibration(runner):
    # Get learnable parameters
    learn_params = [(name, params) for (name, params) in runner.named_parameters()]
    
    # Create optimizer
    optimizer = optim.Adam(runner.parameters(), lr=0.01)
    
    return optimizer


def run_simulation(runner):
    # Get simulation parameters
    num_steps = runner.config['simulation_metadata']['num_steps_per_episode']
    
    # Run simulation steps
    runner.step(num_steps)
    
    # Get final trajectory
    final_trajectory = runner.state_trajectory[-1][-1]
    
    return final_trajectory


def calibration_step(runner, optimizer, target_data):
    # Zero gradients
    optimizer.zero_grad()
    
    # Run simulation
    trajectory = run_simulation(runner)
    
    # Calculate loss (example using infected counts)
    preds = trajectory['environment']['daily_infected']
    loss = torch.nn.functional.mse_loss(preds, target_data)
    
    # Backward pass
    loss.backward()
    
    # Update parameters
    optimizer.step()
    
    return loss.item()


def calibrate_model(method='internal', num_epochs=10):
    for epoch in range(num_epochs):
        if method == 'internal':
            gradients = optimize_internal_params()
        elif method == 'external':
            gradients = optimize_external_params()
        else:  # generator
            gradients = optimize_with_generator()
            
        print(f"Epoch {epoch}, gradients: {gradients}")
        # Add your optimizer step here
        calibration_step()


optimizer = setup_calibration(runner)

# Run calibration loop
for epoch in range(100):
    loss = calibration_step(runner, optimizer, target_data)
    print(f"Epoch {epoch}, Loss: {loss}")