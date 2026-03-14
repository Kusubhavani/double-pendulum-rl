import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import pymunk
import pymunk.pygame_util

class DoublePendulumEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, reward_type="shaped", render_mode=None):
        super().__init__()
        
        self.reward_type = reward_type
        self.render_mode = render_mode
        
        # Screen dimensions
        self.width = 800
        self.height = 600
        self.dt = 1/60.0  # Physics timestep
        
        # Pygame setup
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Double Pendulum RL")
        self.clock = pygame.time.Clock()
        self.draw_options = pymunk.pygame_util.DrawOptions(self.screen)
        
        # Physics space
        self.space = pymunk.Space()
        self.space.gravity = (0, 900)  # Gravity pointing down
        
        # Action space: force applied to cart (-1 to 1, scaled later)
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32
        )
        
        # Observation space: [cart_x, cart_vx, theta1, omega1, theta2, omega2]
        self.observation_space = spaces.Box(
            low=np.array([-np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf], dtype=np.float32),
            high=np.array([np.inf, np.inf, np.inf, np.inf, np.inf, np.inf], dtype=np.float32),
            dtype=np.float32
        )
        
        self.reset()

    def _create_physics_objects(self):
        """Create all physics bodies for the double pendulum"""
        
        # Clear existing space
        self.space = pymunk.Space()
        self.space.gravity = (0, 900)
        
        # Create cart (box)
        cart_mass = 5.0
        cart_size = (80, 40)
        cart_moment = pymunk.moment_for_box(cart_mass, cart_size)
        self.cart = pymunk.Body(cart_mass, cart_moment)
        self.cart.position = (400, 300)
        
        cart_shape = pymunk.Poly.create_box(self.cart, cart_size)
        cart_shape.color = (100, 100, 250, 255)
        self.space.add(self.cart, cart_shape)
        
        # Create track constraints (limit cart movement)
        track_left = pymunk.Body(body_type=pymunk.Body.STATIC)
        track_left.position = (100, 300)
        track_right = pymunk.Body(body_type=pymunk.Body.STATIC)
        track_right.position = (700, 300)
        
        groove_joint = pymunk.GrooveJoint(
            track_left, self.cart, (0, 0), (600, 0), (0, 0)
        )
        self.space.add(groove_joint)
        
        # Create first pole
        pole_mass = 2.0
        pole_length = 120
        pole_moment = pymunk.moment_for_segment(pole_mass, (0, 0), (0, pole_length), 5)
        self.pole1 = pymunk.Body(pole_mass, pole_moment)
        self.pole1.position = self.cart.position
        
        pole1_shape = pymunk.Segment(self.pole1, (0, 0), (0, pole_length), 5)
        pole1_shape.color = (250, 100, 100, 255)
        self.space.add(self.pole1, pole1_shape)
        
        # Joint connecting cart to first pole
        joint1 = pymunk.PivotJoint(self.cart, self.pole1, (0, 0))
        self.space.add(joint1)
        
        # Create second pole
        self.pole2 = pymunk.Body(pole_mass, pole_moment)
        self.pole2.position = self.pole1.position + (0, pole_length)
        
        pole2_shape = pymunk.Segment(self.pole2, (0, 0), (0, pole_length), 5)
        pole2_shape.color = (100, 250, 100, 255)
        self.space.add(self.pole2, pole2_shape)
        
        # Joint connecting first pole to second pole
        joint2 = pymunk.PivotJoint(self.pole1, self.pole2, (0, pole_length))
        self.space.add(joint2)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Recreate physics objects
        self._create_physics_objects()
        
        # Add small random initial angles for variety
        self.pole1.angle = np.random.uniform(-0.1, 0.1)
        self.pole2.angle = np.random.uniform(-0.1, 0.1)
        
        obs = self._get_obs()
        return obs, {}

    def _get_obs(self):
        """Get current observation vector"""
        obs = np.array([
            self.cart.position.x / 400 - 1,  # Normalized cart position
            self.cart.velocity.x / 100,      # Normalized cart velocity
            self.pole1.angle,                 # Pole 1 angle
            self.pole1.angular_velocity / 10, # Normalized angular velocity
            self.pole2.angle,                 # Pole 2 angle
            self.pole2.angular_velocity / 10, # Normalized angular velocity
        ], dtype=np.float32)
        return obs

    def step(self, action):
        # Scale action (-1 to 1) to force (-1000 to 1000)
        force = float(action[0]) * 1000
        
        # Apply force to cart
        self.cart.apply_force_at_local_point((force, 0), (0, 0))
        
        # Step physics
        self.space.step(self.dt)
        
        # Get observation
        obs = self._get_obs()
        
        # Calculate reward
        reward = self._calculate_reward(obs, action)
        
        # Check if episode should terminate
        terminated = self._check_termination()
        truncated = False
        
        return obs, reward, terminated, truncated, {}

    def _calculate_reward(self, obs, action):
        """Calculate reward based on reward_type"""
        # Extract observation components
        cart_x = obs[0]
        theta1 = obs[2]
        theta2 = obs[4]
        omega1 = obs[3]
        omega2 = obs[5]
        
        # Baseline reward: encourage upright position
        baseline_reward = np.cos(theta1) + np.cos(theta2)
        
        if self.reward_type == "baseline":
            return float(baseline_reward)
        
        elif self.reward_type == "shaped":
            # Shaped reward with additional terms
            
            # 1. Center penalty (keep cart centered)
            center_penalty = abs(cart_x) * 0.1
            
            # 2. Velocity penalty (discourage fast swinging)
            velocity_penalty = (abs(omega1) + abs(omega2)) * 0.05
            
            # 3. Action penalty (discourage large forces)
            action_penalty = (action[0] ** 2) * 0.01
            
            # 4. Bonus for stability
            stability_bonus = 0.5 if (abs(omega1) < 0.5 and abs(omega2) < 0.5) else 0
            
            shaped_reward = (
                baseline_reward
                - center_penalty
                - velocity_penalty
                - action_penalty
                + stability_bonus
            )
            
            return float(shaped_reward)
        
        else:
            return float(baseline_reward)

    def _check_termination(self):
        """Check if episode should terminate"""
        # Terminate if cart goes too far
        if self.cart.position.x < 100 or self.cart.position.x > 700:
            return True
        
        # Terminate if poles fall too far
        if abs(self.pole1.angle) > 1.5 or abs(self.pole2.angle) > 1.5:
            return True
        
        return False

    def render(self):
        """Render the environment"""
        if self.render_mode == "human":
            # Handle pygame events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
            
            # Clear screen
            self.screen.fill((255, 255, 255))
            
            # Draw track line
            pygame.draw.line(self.screen, (200, 200, 200), (100, 300), (700, 300), 2)
            
            # Draw physics objects
            self.space.debug_draw(self.draw_options)
            
            # Update display
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])

    def close(self):
        """Clean up resources"""
        pygame.quit()