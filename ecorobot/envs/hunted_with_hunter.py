# Copyright 2024 The Brax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pylint:disable=g-multiple-import
"""Trains an ant to run away from a hunter robot."""

from brax import base
from brax import math
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf
from etils import epath
import jax
from jax import numpy as jp
import mujoco
import os


class HuntedWithHunter(PipelineEnv):
  # pyformat: disable
  """
  ### Description

  This environment is based on the hunted environment but adds a hunter robot
  that moves towards the ant. The ant must learn to run away from the hunter
  while the hunter automatically moves towards the ant's position.

  The ant is a 3D robot consisting of one torso (free rotational body) with four
  legs attached to it with each leg having two links.

  The hunter is a simple sphere that can move in 2D (x, y plane) and automatically
  moves towards the ant's position.

  ### Action Space

  The agent takes a 8-element vector for actions (same as original ant).

  The action space is a continuous `(action, action, action, action, action,
  action, action, action)` all in `[-1, 1]`, where `action` represents the
  numerical torques applied at the hinge joints.

  ### Observation Space

  The observation includes the ant's state plus the hunter's position and
  the distance between ant and hunter.

  ### Rewards

  The reward consists of:

  - *reward_survive*: Every timestep that the ant is alive, it gets a reward of 1.
  - *reward_forward*: A reward for moving forward (same as original).
  - *reward_escape*: A reward for moving away from the hunter.
  - *reward_ctrl*: A negative reward for penalising large actions.
  - *reward_caught*: A large negative reward if the hunter catches the ant.

  ### Starting State

  The ant starts at the origin, and the hunter starts at a random position
  within a certain range.

  ### Episode Termination

  The episode terminates when any of the following happens:

  1. The episode duration reaches a 1000 timesteps
  2. The ant falls (z < 0.2)
  3. The hunter catches the ant (distance < threshold)
  """
  # pyformat: enable

  def __init__(
      self,
      ctrl_cost_weight=0.5,
      use_contact_forces=False,
      contact_cost_weight=5e-4,
      healthy_reward=1.0,
      terminate_when_unhealthy=True,
      healthy_z_range=(0.2, 1.0),
      contact_force_range=(-1.0, 1.0),
      reset_noise_scale=0.1,
      exclude_current_positions_from_observation=True,
      hunter_speed=2.0,
      hunter_spawn_range=10.0,
      catch_distance=0.5,
      escape_reward_weight=1.0,
      caught_penalty=-100.0,
      backend='generalized',
      **kwargs,
  ):
    # Load the combined ant and hunter system
    combined_path = epath.Path(__file__).parent.parent / 'robots/assets/ant_with_hunter.xml'
    sys = mjcf.load(combined_path)

    n_frames = 5

    if backend in ['spring', 'positional']:
      sys = sys.tree_replace({'opt.timestep': 0.005})
      n_frames = 10

    if backend == 'mjx':
      sys = sys.tree_replace({
          'opt.solver': mujoco.mjtSolver.mjSOL_NEWTON,
          'opt.disableflags': mujoco.mjtDisableBit.mjDSBL_EULERDAMP,
          'opt.iterations': 1,
          'opt.ls_iterations': 4,
      })

    if backend == 'positional':
      sys = sys.replace(
          actuator=sys.actuator.replace(
              gear=200 * jp.ones_like(sys.actuator.gear)
          )
      )

    kwargs['n_frames'] = kwargs.get('n_frames', n_frames)

    super().__init__(sys=sys, backend=backend, **kwargs)

    self._ctrl_cost_weight = ctrl_cost_weight
    self._use_contact_forces = use_contact_forces
    self._contact_cost_weight = contact_cost_weight
    self._healthy_reward = healthy_reward
    self._terminate_when_unhealthy = terminate_when_unhealthy
    self._healthy_z_range = healthy_z_range
    self._contact_force_range = contact_force_range
    self._reset_noise_scale = reset_noise_scale
    self._exclude_current_positions_from_observation = (
        exclude_current_positions_from_observation
    )
    self._hunter_speed = hunter_speed
    self._hunter_spawn_range = hunter_spawn_range
    self._catch_distance = catch_distance
    self._escape_reward_weight = escape_reward_weight
    self._caught_penalty = caught_penalty

    if self._use_contact_forces:
      raise NotImplementedError('use_contact_forces not implemented.')



  def reset(self, rng: jax.Array) -> State:
    """Resets the environment to an initial state."""
    rng, rng1, rng2, rng3 = jax.random.split(rng, 4)

    # Reset ant position
    low, hi = -self._reset_noise_scale, self._reset_noise_scale
    q = self.sys.init_q + jax.random.uniform(
        rng1, (self.sys.q_size(),), minval=low, maxval=hi
    )
    qd = hi * jax.random.normal(rng2, (self.sys.qd_size(),))

    # Initialize hunter at random position
    hunter_pos = jax.random.uniform(
        rng3, (2,), 
        minval=-self._hunter_spawn_range, 
        maxval=self._hunter_spawn_range
    )
    
    # Set hunter position in the system state
    # The hunter is the second body, so we need to set its x,y position
    # The ant has 15 DOFs, so hunter positions are at indices 15 and 16
    q = q.at[15:17].set(hunter_pos)  # Set hunter x,y position
    
    pipeline_state = self.pipeline_init(q, qd)
    obs = self._get_obs(pipeline_state)

    reward, done, zero = jp.zeros(3)
    metrics = {
        'reward_forward': zero,
        'reward_survive': zero,
        'reward_ctrl': zero,
        'reward_contact': zero,
        'reward_escape': zero,
        'reward_caught': zero,
        'x_position': zero,
        'y_position': zero,
        'distance_from_origin': zero,
        'x_velocity': zero,
        'y_velocity': zero,
        'forward_reward': zero,
        'hunter_distance': zero,
        'hunter_x': hunter_pos[0],
        'hunter_y': hunter_pos[1],
    }
    
    return State(pipeline_state, obs, reward, done, metrics)

  def step(self, state: State, action: jax.Array) -> State:
    """Run one timestep of the environment's dynamics."""
    pipeline_state0 = state.pipeline_state
    assert pipeline_state0 is not None
    
    # Get current hunter position from the system state
    hunter_pos = pipeline_state0.x.pos[1][:2]  # hunter is the second body
    
    # Create combined action for ant and hunter
    # Ant actions are the first 8 elements
    ant_action = action[:8]
    
    # Calculate hunter action to move towards ant
    ant_pos = pipeline_state0.x.pos[0]
    ant_pos_2d = ant_pos[:2]  # x, y coordinates
    
    # Calculate direction to ant
    direction = ant_pos_2d - hunter_pos
    distance = jp.linalg.norm(direction)
    
    # Create hunter action (4 actuators: x+, x-, y+, y-)
    hunter_action = jp.zeros(4)
    if distance > 0:
      direction = direction / distance
      # Map direction to actuator actions
      if direction[0] > 0:  # move right
        hunter_action = hunter_action.at[0].set(1.0)
      else:  # move left
        hunter_action = hunter_action.at[2].set(1.0)
      
      if direction[1] > 0:  # move forward
        hunter_action = hunter_action.at[1].set(1.0)
      else:  # move backward
        hunter_action = hunter_action.at[3].set(1.0)
    
    # Combine actions
    combined_action = jp.concatenate([ant_action, hunter_action])
    
    # Update both ant and hunter state
    pipeline_state = self.pipeline_step(pipeline_state0, combined_action)
    
    # Get updated positions
    ant_pos = pipeline_state.x.pos[0]
    ant_pos_2d = ant_pos[:2]
    hunter_pos = pipeline_state.x.pos[1][:2]
    
    # Calculate rewards
    velocity = (pipeline_state.x.pos[0] - pipeline_state0.x.pos[0]) / self.dt
    forward_reward = velocity[0]

    min_z, max_z = self._healthy_z_range
    is_healthy = jp.where(pipeline_state.x.pos[0, 2] < min_z, 0.0, 1.0)
    is_healthy = jp.where(pipeline_state.x.pos[0, 2] > max_z, 0.0, is_healthy)
    
    if self._terminate_when_unhealthy:
      healthy_reward = self._healthy_reward
    else:
      healthy_reward = self._healthy_reward * is_healthy
    
    ctrl_cost = self._ctrl_cost_weight * jp.sum(jp.square(action))
    contact_cost = 0.0
    
    # Calculate escape reward
    new_distance = jp.linalg.norm(ant_pos_2d - hunter_pos)
    escape_reward = self._escape_reward_weight * (distance - new_distance)  # Positive if moving away
    
    # Check if caught
    is_caught = jp.where(new_distance < self._catch_distance, 1.0, 0.0)
    caught_reward = self._caught_penalty * is_caught
    
    # Update observation
    obs = self._get_obs(pipeline_state)
    
    # Calculate total reward
    reward = forward_reward + healthy_reward - ctrl_cost - contact_cost + escape_reward + caught_reward
    
    # Episode termination
    done = jp.maximum(1.0 - is_healthy, is_caught) if self._terminate_when_unhealthy else is_caught
    
    # Update metrics
    state.metrics.update(
        reward_forward=forward_reward,
        reward_survive=healthy_reward,
        reward_ctrl=-ctrl_cost,
        reward_contact=-contact_cost,
        reward_escape=escape_reward,
        reward_caught=caught_reward,
        x_position=pipeline_state.x.pos[0, 0],
        y_position=pipeline_state.x.pos[0, 1],
        distance_from_origin=math.safe_norm(pipeline_state.x.pos[0]),
        x_velocity=velocity[0],
        y_velocity=velocity[1],
        forward_reward=forward_reward,
        hunter_distance=new_distance,
        hunter_x=hunter_pos[0],
        hunter_y=hunter_pos[1],
    )
    
    return state.replace(
        pipeline_state=pipeline_state, obs=obs, reward=reward, done=done
    )

  def _get_obs(self, pipeline_state: base.State) -> jax.Array:
    """Observe ant body position and velocities, plus hunter information."""
    qpos = pipeline_state.q
    qvel = pipeline_state.qd

    if self._exclude_current_positions_from_observation:
      qpos = pipeline_state.q[2:]

    # Get ant and hunter positions
    ant_pos = pipeline_state.x.pos[0]
    ant_pos_2d = ant_pos[:2]
    hunter_pos = pipeline_state.x.pos[1][:2]  # hunter is the second body
    
    # Calculate distance to hunter
    distance_to_hunter = jp.linalg.norm(ant_pos_2d - hunter_pos)
    
    # Combine ant state with hunter information
    ant_obs = jp.concatenate([qpos] + [qvel])
    hunter_obs = jp.concatenate([hunter_pos, jp.array([distance_to_hunter])])
    
    return jp.concatenate([ant_obs, hunter_obs]) 