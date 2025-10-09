import time
import random
import traceback
import logging
import numpy as np
import pygame
from simulation.connection import carla
from simulation.sensors import CameraSensor, CameraSensorEnv, CollisionSensor
from simulation.settings import *
from simulation import indian_roads_simulator as irs

logger = logging.getLogger(__name__)


class CarlaEnvironment():

    CAMERA_POLL_TIMEOUT = 2.0
    CAMERA_POLL_SLEEP = 0.01

    def __init__(self, client, world, town, checkpoint_frequency=100, continuous_action=True, scenario=None) -> None:

        self.client = client
        self.world = world
        self.blueprint_library = self.world.get_blueprint_library()
        self.map = self.world.get_map()
        self.action_space = self.get_discrete_action_space()
        self.continuous_action_space = continuous_action
        self.display_on = VISUAL_DISPLAY
        self.vehicle = None
        self.settings = None
        self.current_waypoint_index = 0
        self.checkpoint_waypoint_index = 0
        self.fresh_start = True
        self.checkpoint_frequency = checkpoint_frequency
        self.route_waypoints = None
        self.town = town

        self.scenario = scenario

        self.scenario_actors = []
        self.scenario_controllers = []
        self.sensor_wrappers = []

        # Objects to be kept alive
        self.camera_obj = None
        self.env_camera_obj = None
        self.collision_obj = None
        self.lane_invasion_obj = None

        self.sensor_list = list()
        self.actor_list = list()
        self.walker_list = list()

        # spawn some pedestrians
        try:
            self.create_pedestrians()
        except Exception:
            logger.exception("create_pedestrians failed during init; continuing without walkers")

    # ----------------------
    # Helper utilities
    # ----------------------
    def _wait_for_camera_frame(self, camera_obj, timeout=CAMERA_POLL_TIMEOUT):
        start = time.time()
        while time.time() - start < timeout:
            if camera_obj is None:
                return False
            frames = getattr(camera_obj, "front_camera", None)
            if frames and len(frames) > 0:
                return True
            time.sleep(self.CAMERA_POLL_SLEEP)
        return False

    def _actor_exists(self, actor) -> bool:
        """
        Return True if the given actor (object or int id) still exists on the server.
        This uses self.world.get_actor(id) which returns None if the actor is gone.
        """
        try:
            # If caller passed an integer id, use it directly
            actor_id = actor if isinstance(actor, int) else getattr(actor, "id", None)
            if actor_id is None:
                # fallback to an 'is_alive' attribute if present (best-effort)
                return bool(getattr(actor, "is_alive", False))
            # world.get_actor returns None if the actor id is not present on the server
            return self.world.get_actor(actor_id) is not None
        except Exception:
            # If anything goes wrong, be conservative and say it doesn't exist
            return False

    def _filter_existing_actor_ids(self, actor_iterable):
        """
        Given an iterable of actor objects or ids, return a list of ids that still exist.
        """
        ids = []
        for a in (actor_iterable or []):
            try:
                aid = a if isinstance(a, int) else getattr(a, "id", None)
                if aid is not None and self.world.get_actor(aid) is not None:
                    ids.append(aid)
            except Exception:
                # ignore problematic entries
                continue
        return ids

    def _safe_destroy_actors(self, actor_handles):
        if not actor_handles:
            return
        for a in list(actor_handles):
            try:
                if not self._actor_exists(a):
                    logger.debug("Skipping destroy; actor already dead or missing: %r", getattr(a, "id", a))
                    continue
                if hasattr(a, "destroy") and callable(a.destroy):
                    a.destroy()
                else:
                    # fallback: try batch destroy by id, but only if still exists
                    aid = a if isinstance(a, int) else getattr(a, "id", None)
                    if aid is not None:
                        try:
                            self.client.apply_batch([carla.command.DestroyActor(aid)])
                        except Exception:
                            logger.debug("Batch destroy failed for actor id %r: %s", aid, traceback.format_exc())
            except Exception:
                logger.debug("Failed to destroy actor %r: %s", a, traceback.format_exc())

    # A reset function for reseting our environment.
    def reset(self):
        try:
            # Safe, best-effort destroy of previous sensors and actors
            # replaced the previous inline _destroy_actor_list with the centralized helper
            self._safe_destroy_actors(self.sensor_list)
            self._safe_destroy_actors(self.actor_list)

            # finally clear lists (we'll collect new ones below)
            self.sensor_list.clear()
            self.actor_list.clear()

            # Ensure any leftover sensor references are removed
            self.remove_sensors()

            # Blueprint of our main vehicle
            vehicle_bp = self.get_vehicle(CAR_NAME)

            # Choose spawn transform depending on town
            if self.town == "Town07":
                transform = self.map.get_spawn_points()[38]  # Town7 is 38
                self.total_distance = 750
            elif self.town == "Town02":
                transform = self.map.get_spawn_points()[1]  # Town2 is 1
                self.total_distance = 780
            else:
                transform = random.choice(self.map.get_spawn_points())
                self.total_distance = 250

            # spawn vehicle
            self.vehicle = self.world.try_spawn_actor(vehicle_bp, transform)
            if self.vehicle is None:
                raise RuntimeError("Failed to spawn ego vehicle at transform %r" % (transform,))
            self.actor_list.append(self.vehicle)

            # Camera Sensor (wrapper object + actor)
            self.camera_obj = CameraSensor(self.vehicle)
            self.sensor_wrappers.append(self.camera_obj)
            
            try:
                sensor_actor = getattr(self.camera_obj, "sensor", None)
                if sensor_actor is not None:
                    self.sensor_list.append(sensor_actor)

                    # DEBUG: log the sensor type and id so CARLA warning messages can be correlated
                    actor_type = getattr(sensor_actor, "type_id", None) or repr(sensor_actor)
                    actor_id = getattr(sensor_actor, "id", None) or (sensor_actor if isinstance(sensor_actor, int) else None)
                    logger.info("Spawned front camera actor: %s (id=%s)", actor_type, actor_id)
            except Exception:
                logger.debug("camera_obj.sensor not available or append failed")

            # wait for and pop a frame (use the helper)
            if not self._wait_for_camera_frame(self.camera_obj):
                logger.warning("CameraSensor did not deliver a frame within timeout; image_obs will be None")
                self.image_obs = None
            else:
                self.image_obs = self.camera_obj.front_camera.pop(-1)

            # Third person view
            if self.display_on:
                self.env_camera_obj = CameraSensorEnv(self.vehicle)
                self.sensor_wrappers.append(self.env_camera_obj)
                try:
                    sensor_actor = getattr(self.env_camera_obj, "sensor", None)
                    if sensor_actor is not None:
                        self.sensor_list.append(sensor_actor)

                        # DEBUG: log the env camera actor
                        actor_type = getattr(sensor_actor, "type_id", None) or repr(sensor_actor)
                        actor_id = getattr(sensor_actor, "id", None) or (sensor_actor if isinstance(sensor_actor, int) else None)
                        logger.info("Spawned env camera actor: %s (id=%s)", actor_type, actor_id)
                except Exception:
                    logger.debug("env_camera_obj.sensor not available or append failed")

            # Collision sensor
            self.collision_obj = CollisionSensor(self.vehicle)
            self.sensor_wrappers.append(self.collision_obj)
            self.collision_history = getattr(self.collision_obj, "collision_data", [])
            try:
                sensor_actor = getattr(self.collision_obj, "sensor", None)
                if sensor_actor is not None:
                    self.sensor_list.append(sensor_actor)

                    # DEBUG: log the collision sensor actor
                    actor_type = getattr(sensor_actor, "type_id", None) or repr(sensor_actor)
                    actor_id = getattr(sensor_actor, "id", None) or (sensor_actor if isinstance(sensor_actor, int) else None)
                    logger.info("Spawned collision actor: %s (id=%s)", actor_type, actor_id)
            except Exception:
                logger.debug("collision_obj.sensor not available or append failed")

            # set up scenario actors if requested
            if self.scenario == "indian_roads":
                try:
                    logger.info("Spawning indian_roads scenario actors...")
                    # spawn road irregularities and garbage (returns lists of actor objects)
                    road_irregs = irs.spawn_road_irregularities(self.world, self.blueprint_library) or []
                    garbage = irs.spawn_garbage(self.world, self.blueprint_library) or []

                    # spawn pedestrians (returns (pedestrians, walker_controllers))
                    pedestrians, walker_controllers = irs.spawn_pedestrians(self.world, self.blueprint_library, self.client)
                    pedestrians = pedestrians or []
                    walker_controllers = walker_controllers or []

                    # spawn traffic - requires a traffic manager object
                    try:
                        tm = self.client.get_trafficmanager()
                    except Exception:
                        tm = None
                        logger.debug("Could not get traffic manager; spawn_traffic may fail or be limited")
                    vehicles = []
                    if tm is not None:
                        vehicles = irs.spawn_traffic(self.world, self.blueprint_library, tm) or []

                    # store references so cleanup will remove them
                    for a in (road_irregs + garbage + vehicles + pedestrians):
                        if a is not None:
                            try:
                                self.actor_list.append(a)
                                self.scenario_actors.append(a)
                                actor_type = getattr(a, "type_id", None) or repr(a)
                                actor_id = getattr(a, "id", None) or (a if isinstance(a, int) else None)
                                logger.info("Scenario actor appended: %s (id=%s)", actor_type, actor_id)
                            except Exception:
                                logger.debug("Failed appending scenario actor %r", a)

                    for c in walker_controllers:
                        if c is not None:
                            try:
                                self.actor_list.append(c)
                                self.scenario_controllers.append(c)
                                actor_type = getattr(c, "type_id", None) or repr(c)
                                actor_id = getattr(c, "id", None) or (c if isinstance(c, int) else None)
                                logger.info("Scenario controller appended: %s (id=%s)", actor_type, actor_id)
                            except Exception:
                                logger.debug("Failed appending scenario controller %r", c)
                except Exception:
                    logger.exception("Failed to spawn indian_roads scenario actors; continuing without them")

            # Initialize episode variables
            self.timesteps = 0
            self.rotation = self.vehicle.get_transform().rotation.yaw
            self.previous_location = self.vehicle.get_location()
            self.distance_traveled = 0.0
            self.center_lane_deviation = 0.0
            self.target_speed = 22  # km/h
            self.max_speed = 25.0
            self.min_speed = 15.0
            self.max_distance_from_center = 3
            self.throttle = float(0.0)
            self.previous_steer = float(0.0)
            self.velocity = float(0.0)
            self.distance_from_center = float(0.0)
            self.angle = float(0.0)
            self.center_lane_deviation = 0.0
            self.distance_covered = 0.0

            # Route/waypoint construction or teleport to checkpoint
            if self.fresh_start:
                self.current_waypoint_index = 0
                self.route_waypoints = list()
                self.waypoint = self.map.get_waypoint(self.vehicle.get_location(), project_to_road=True,
                                                      lane_type=(carla.LaneType.Driving))
                current_waypoint = self.waypoint
                self.route_waypoints.append(current_waypoint)
                for x in range(self.total_distance):
                    if self.town == "Town07":
                        if x < 650:
                            next_waypoint = current_waypoint.next(1.0)[0]
                        else:
                            next_waypoint = current_waypoint.next(1.0)[-1]
                    elif self.town == "Town02":
                        if x < 650:
                            next_waypoint = current_waypoint.next(1.0)[-1]
                        else:
                            next_waypoint = current_waypoint.next(1.0)[0]
                    else:
                        next_waypoint = current_waypoint.next(1.0)[0]
                    self.route_waypoints.append(next_waypoint)
                    current_waypoint = next_waypoint
            else:
                # Teleport vehicle to last checkpoint
                if not self.route_waypoints:
                    raise RuntimeError("No route_waypoints available to teleport to checkpoint")
                waypoint = self.route_waypoints[self.checkpoint_waypoint_index % len(self.route_waypoints)]
                transform = waypoint.transform
                self.vehicle.set_transform(transform)
                self.current_waypoint_index = self.checkpoint_waypoint_index

            self.navigation_obs = np.array([self.throttle, self.velocity, self.previous_steer,
                                            self.distance_from_center, self.angle])

            time.sleep(0.5)
            # clear collision history
            try:
                if self.collision_history is not None:
                    self.collision_history.clear()
            except Exception:
                logger.debug("Failed to clear collision_history")

            self.episode_start_time = time.time()

            return (self.image_obs, self.navigation_obs)

        except Exception as e:
            logger.exception("Exception in reset(): %s", e)
            # attempt to destroy only actor ids that still exist to avoid CARLA warnings
            try:
                sensor_ids = self._filter_existing_actor_ids(self.sensor_list)
                if sensor_ids:
                    self.client.apply_batch([carla.command.DestroyActor(x) for x in sensor_ids])
            except Exception:
                self._safe_destroy_actors(self.sensor_list)
            try:
                actor_ids = self._filter_existing_actor_ids(self.actor_list)
                if actor_ids:
                    self.client.apply_batch([carla.command.DestroyActor(x) for x in actor_ids])
            except Exception:
                self._safe_destroy_actors(self.actor_list)
            try:
                walker_ids = [x for x in self.walker_list if isinstance(x, int) and self.world.get_actor(x) is not None]
                if walker_ids:
                    self.client.apply_batch([carla.command.DestroyActor(x) for x in walker_ids])
            except Exception:
                logger.debug("Failed to destroy walkers")
            self.sensor_list.clear()
            self.actor_list.clear()
            self.remove_sensors()
            self.scenario_actors.clear()
            self.scenario_controllers.clear()
            if self.display_on:
                try:
                    pygame.quit()
                except Exception:
                    logger.debug("pygame.quit() failed")
            raise

    # ----------------------------------------------------------------
    # Step method is used for implementing actions taken by our agent
    # ----------------------------------------------------------------

    def step(self, action_idx):
        try:
            self.timesteps += 1
            self.fresh_start = False

            # Velocity of the vehicle
            velocity = self.vehicle.get_velocity()
            self.velocity = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2) * 3.6

            # Action from action space for controlling the vehicle
            if self.continuous_action_space:
                steer = float(action_idx[0])
                steer = max(min(steer, 1.0), -1.0)
                throttle = float((action_idx[1] + 1.0) / 2)
                throttle = max(min(throttle, 1.0), 0.0)
                self.vehicle.apply_control(carla.VehicleControl(steer=self.previous_steer * 0.9 + steer * 0.1,
                                                               throttle=self.throttle * 0.9 + throttle * 0.1))
                self.previous_steer = steer
                self.throttle = throttle
            else:
                # discrete action
                if not isinstance(action_idx, (int, np.integer)):
                    raise ValueError("Discrete action expected an int index into action_space")
                steer = float(self.action_space[action_idx])
                if self.velocity < 20.0:
                    self.vehicle.apply_control(carla.VehicleControl(steer=self.previous_steer * 0.9 + steer * 0.1,
                                                                   throttle=1.0))
                else:
                    self.vehicle.apply_control(carla.VehicleControl(steer=self.previous_steer * 0.9 + steer * 0.1))
                self.previous_steer = steer
                self.throttle = 1.0

            # Traffic Light state: override red to green for training convenience
            if self.vehicle.is_at_traffic_light():
                traffic_light = self.vehicle.get_traffic_light()
                if traffic_light.get_state() == carla.TrafficLightState.Red:
                    traffic_light.set_state(carla.TrafficLightState.Green)

            self.collision_history = getattr(self.collision_obj, "collision_data", [])

            # Rotation of the vehicle relative to map/lane
            self.rotation = self.vehicle.get_transform().rotation.yaw

            # Location of the car
            self.location = self.vehicle.get_location()

            # Keep track of closest waypoint on the route
            waypoint_index = self.current_waypoint_index
            for _ in range(len(self.route_waypoints)):
                next_waypoint_index = waypoint_index + 1
                wp = self.route_waypoints[next_waypoint_index % len(self.route_waypoints)]
                dot = np.dot(self.vector(wp.transform.get_forward_vector())[:2],
                             self.vector(self.location - wp.transform.location)[:2])
                if dot > 0.0:
                    waypoint_index += 1
                else:
                    break

            self.current_waypoint_index = waypoint_index

            # Calculate deviation from center of the lane
            self.current_waypoint = self.route_waypoints[self.current_waypoint_index % len(self.route_waypoints)]
            self.next_waypoint = self.route_waypoints[(self.current_waypoint_index + 1) % len(self.route_waypoints)]
            self.distance_from_center = self.distance_to_line(self.vector(self.current_waypoint.transform.location),
                                                             self.vector(self.next_waypoint.transform.location),
                                                             self.vector(self.location))
            self.center_lane_deviation += self.distance_from_center

            # Angle difference between vehicle forward vector and waypoint forward
            fwd = self.vector(self.vehicle.get_velocity())
            wp_fwd = self.vector(self.current_waypoint.transform.rotation.get_forward_vector())
            self.angle = self.angle_diff(fwd, wp_fwd)

            # Update checkpoint for training
            if not self.fresh_start and self.checkpoint_frequency is not None:
                self.checkpoint_waypoint_index = (self.current_waypoint_index // self.checkpoint_frequency) * self.checkpoint_frequency

            # Compute reward and done flags
            done = False
            reward = 0.0

            if len(self.collision_history) != 0:
                done = True
                reward = -10.0
            elif self.distance_from_center > self.max_distance_from_center:
                done = True
                reward = -10.0
            elif self.episode_start_time + 10 < time.time() and self.velocity < 1.0:
                reward = -10.0
                done = True
            elif self.velocity > self.max_speed:
                reward = -10.0
                done = True

            # Shaped rewards: centering and alignment factors
            centering_factor = max(1.0 - self.distance_from_center / self.max_distance_from_center, 0.0)
            angle_factor = max(1.0 - abs(self.angle / np.deg2rad(20)), 0.0)

            if not done:
                if self.continuous_action_space:
                    if self.velocity < self.min_speed:
                        reward = (self.velocity / self.min_speed) * centering_factor * angle_factor
                    elif self.velocity > self.target_speed:
                        reward = (1.0 - (self.velocity - self.target_speed) / (self.max_speed - self.target_speed)) * centering_factor * angle_factor
                    else:
                        reward = 1.0 * centering_factor * angle_factor
                else:
                    reward = 1.0 * centering_factor * angle_factor

            # Episode truncation and route completion handling
            if self.timesteps >= 7500:
                done = True
            elif self.current_waypoint_index >= len(self.route_waypoints) - 2:
                done = True
                self.fresh_start = True
                if self.checkpoint_frequency is not None:
                    if self.checkpoint_frequency < self.total_distance // 2:
                        self.checkpoint_frequency += 2
                    else:
                        self.checkpoint_frequency = None
                        self.checkpoint_waypoint_index = 0

            # Wait for a new camera frame with timeout
            if not self._wait_for_camera_frame(self.camera_obj):
                logger.warning("Timeout waiting for camera frame in step(); image_obs will be None")
                self.image_obs = None
            else:
                self.image_obs = self.camera_obj.front_camera.pop(-1)

            normalized_velocity = self.velocity / self.target_speed if self.target_speed else 0.0
            normalized_distance_from_center = self.distance_from_center / self.max_distance_from_center if self.max_distance_from_center else 0.0
            normalized_angle = abs(self.angle / np.deg2rad(20))
            self.navigation_obs = np.array([self.throttle, self.velocity, normalized_velocity,
                                            normalized_distance_from_center, normalized_angle])

            # Clean up spawned objects if episode ended
            if done:
                try:
                    self.center_lane_deviation = self.center_lane_deviation / max(self.timesteps, 1)
                except Exception:
                    logger.debug("Failed computing center_lane_deviation average")
                self.distance_covered = abs(self.current_waypoint_index - self.checkpoint_waypoint_index)

                # destroy sensors and actors (use safe helper)
                self._safe_destroy_actors(self.sensor_list)
                self.remove_sensors()

                self._safe_destroy_actors(self.actor_list)
                # keep actor_list cleared for safety
                self.actor_list.clear()

            obs = (self.image_obs, self.navigation_obs)
            info = {"distance_covered": self.distance_covered, "center_lane_deviation": self.center_lane_deviation}
            return (obs, reward, done, info)

        except Exception as e:
            logger.exception("Exception in step(): %s", e)
            # attempt cleanup and re-raise so caller can handle
            try:
                sensor_ids = self._filter_existing_actor_ids(self.sensor_list)
                if sensor_ids:
                    self.client.apply_batch([carla.command.DestroyActor(x) for x in sensor_ids])
            except Exception:
                self._safe_destroy_actors(self.sensor_list)
            try:
                actor_ids = self._filter_existing_actor_ids(self.actor_list)
                if actor_ids:
                    self.client.apply_batch([carla.command.DestroyActor(x) for x in actor_ids])
            except Exception:
                self._safe_destroy_actors(self.actor_list)
            self.sensor_list.clear()
            self.actor_list.clear()
            self.remove_sensors()
            if self.display_on:
                try:
                    pygame.quit()
                except Exception:
                    logger.debug("pygame.quit() failed")
            raise

    # -------------------------------------------------
    # Creating and Spawning Pedestrians in our world
    # -------------------------------------------------

    def create_pedestrians(self):
        try:
            walker_spawn_points = []
            for i in range(NUMBER_OF_PEDESTRIAN):
                spawn_point_ = carla.Transform()
                loc = self.world.get_random_location_from_navigation()
                if loc is not None:
                    spawn_point_.location = loc
                    walker_spawn_points.append(spawn_point_)

            for spawn_point_ in walker_spawn_points:
                walker_bp = random.choice(self.blueprint_library.filter('walker.pedestrian.*'))
                walker_controller_bp = self.blueprint_library.find('controller.ai.walker')
                if walker_bp.has_attribute('is_invincible'):
                    walker_bp.set_attribute('is_invincible', 'false')
                if walker_bp.has_attribute('speed'):
                    walker_bp.set_attribute('speed', (walker_bp.get_attribute('speed').recommended_values[1]))
                else:
                    walker_bp.set_attribute('speed', 0.0)
                walker = self.world.try_spawn_actor(walker_bp, spawn_point_)
                if walker is not None:
                    walker_controller = self.world.spawn_actor(walker_controller_bp, carla.Transform(), walker)
                    # store actor ids
                    self.walker_list.append(walker_controller.id)
                    self.walker_list.append(walker.id)

            # start walker control for each pair
            if self.walker_list:
                all_actors = self.world.get_actors(self.walker_list)
                for i in range(0, len(self.walker_list), 2):
                    try:
                        all_actors[i].start()
                        all_actors[i].go_to_location(self.world.get_random_location_from_navigation())
                    except Exception:
                        logger.debug("Failed starting walker %d", i)
        except Exception:
            logger.exception("create_pedestrians failed")
            try:
                self.client.apply_batch([carla.command.DestroyActor(x) for x in self.walker_list])
            except Exception:
                logger.debug("Failed to destroy walker actors during exception")
            self.walker_list.clear()

    # ---------------------------------------------------
    # Creating and Spawning other vehicles in our world|
    # ---------------------------------------------------
    def set_other_vehicles(self):
        try:
            for _ in range(0, NUMBER_OF_VEHICLES):
                spawn_point = random.choice(self.map.get_spawn_points())
                bp_vehicle = random.choice(self.blueprint_library.filter('vehicle'))
                other_vehicle = self.world.try_spawn_actor(bp_vehicle, spawn_point)
                if other_vehicle is not None:
                    other_vehicle.set_autopilot(True)
                    self.actor_list.append(other_vehicle)
            logger.info("NPC vehicles have been generated in autopilot mode.")
        except Exception:
            logger.exception("set_other_vehicles failed")
            try:
                self.client.apply_batch([carla.command.DestroyActor(x) for x in self.actor_list])
            except Exception:
                self._safe_destroy_actors(self.actor_list)
            self.actor_list.clear()

    # --------------------------------------------------
    # Extra helper methods (names explain their purpose)
    # --------------------------------------------------

    def change_town(self, new_town):
        """
        Change the loaded world and refresh dependent attributes.
        """
        self.world = self.client.load_world(new_town)
        # refresh cached handles
        self.map = self.world.get_map()
        self.blueprint_library = self.world.get_blueprint_library()

    def get_world(self) -> object:
        return self.world

    def get_blueprint_library(self) -> object:
        return self.blueprint_library

    def angle_diff(self, v0, v1):
        angle = np.arctan2(v1[1], v1[0]) - np.arctan2(v0[1], v0[0])
        if angle > np.pi:
            angle -= 2 * np.pi
        elif angle <= -np.pi:
            angle += 2 * np.pi
        return angle

    def distance_to_line(self, A, B, p):
        num = np.linalg.norm(np.cross(B - A, A - p))
        denom = np.linalg.norm(B - A)
        if np.isclose(denom, 0):
            return np.linalg.norm(p - A)
        return num / denom

    def vector(self, v):
        if isinstance(v, carla.Location) or isinstance(v, carla.Vector3D):
            return np.array([v.x, v.y, v.z])
        elif isinstance(v, carla.Rotation):
            return np.array([v.pitch, v.yaw, v.roll])
        return np.zeros(3)

    def get_discrete_action_space(self):
        action_space = np.array([
            -0.50,
            -0.30,
            -0.10,
            0.0,
            0.10,
            0.30,
            0.50
        ])
        return action_space

    def get_vehicle(self, vehicle_name):
        blueprint = self.blueprint_library.filter(vehicle_name)[0]
        if blueprint.has_attribute('color'):
            color = random.choice(blueprint.get_attribute('color').recommended_values)
            blueprint.set_attribute('color', color)
        return blueprint

    def set_vehicle(self, vehicle_bp, spawn_points):
        spawn_point = random.choice(spawn_points) if spawn_points else carla.Transform()
        self.vehicle = self.world.try_spawn_actor(vehicle_bp, spawn_point)
        if self.vehicle is not None:
            self.actor_list.append(self.vehicle)

    def remove_sensors(self):
        
        # First attempt to destroy actor objects recorded in self.sensor_list
        for sensor_actor in list(self.sensor_list):
            try:
                if hasattr(sensor_actor, "destroy") and callable(sensor_actor.destroy):
                    sensor_actor.destroy()
                else:
                    # fallback: try batch destroy with id
                    try:
                        self.client.apply_batch([carla.command.DestroyActor(sensor_actor)])
                    except Exception:
                        logger.debug("Could not batch-destroy sensor actor %r", sensor_actor)
            except Exception:
                logger.debug("Failed to destroy sensor actor %r: %s", sensor_actor, traceback.format_exc())

        # Clear sensor actor tracking list
        self.sensor_list.clear()

        # If there are wrapper objects that spawn/own sensors, try to stop/close them if they expose methods
        for wrapper in list(getattr(self, "sensor_wrappers", [])):
            try:
                # If wrapper has an explicit cleanup API, call it (best-effort)
                if hasattr(wrapper, "stop") and callable(wrapper.stop):
                    try:
                        wrapper.stop()
                    except Exception:
                        pass
                # Don't attempt to destroy underlying actor again here; we already tried above.
            except Exception:
                logger.debug("Failed while cleaning wrapper %r: %s", wrapper, traceback.format_exc())

        # Now remove wrapper references so they can be GC'd
        self.sensor_wrappers = []
        self.camera_obj = None
        self.collision_obj = None
        self.lane_invasion_obj = None
        self.env_camera_obj = None
        self.front_camera = None
        self.collision_history = None
        self.wrong_maneuver = None
