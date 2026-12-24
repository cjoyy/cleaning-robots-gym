"""Rendering for the cleaning robot environment."""

import os

import numpy as np
from gymnasium import error


class CleaningRobotRenderer:
    def __init__(self):
        self._window = None
        self._window_size = None
        self._clock = None
        self._font = None
        self._small_font = None
        self._title_font = None
        self._mono_font = None
        self._pygame = None

    def _load_pygame(self):
        if self._pygame is not None:
            return self._pygame
        try:
            import pygame
        except ImportError as exc:
            raise error.DependencyNotInstalled(
                "pygame is required for render_mode='human' and render_mode='rgb_array'. "
                "Install it with `pip install pygame`."
            ) from exc
        self._pygame = pygame
        return pygame

    def _render_ansi(self, env) -> str:
        if env._current_state is None:
            return "Environment not initialized. Call reset() first.\n"

        state = env._current_state
        rows = []
        for row in range(1, env.grid_rows + 1):
            tokens = []
            for col in range(1, env.grid_cols + 1):
                pos = (row, col)
                if pos == state.robot_pos:
                    token = "R"
                elif pos == env.dock_pos:
                    token = "D"
                elif pos in set(state.obstacles):
                    token = "O"
                else:
                    level = int(state.dirt[env.cell_to_idx[pos]])
                    token = "." if level == 0 else str(level)
                tokens.append(token)
            rows.append(" ".join(tokens))
        return (
            "\n".join(rows)
            + f"\nstep={env._step_count} battery={state.battery} "
            + f"total_dirt={sum(state.dirt)}\n"
        )

    def _render_frame(
        self,
        env,
        robot_progress: float = 1.0,
        ui_progress: float = 1.0,
        boom_phase: float = 1.0,
        collision_phase: float = 1.0,
        show_home: bool = False,
    ) -> np.ndarray:
        if env._current_state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        pygame = self._load_pygame()
        pygame.init()
        if self._font is None:
            pygame.font.init()
            self._font = pygame.font.SysFont("segoeui", 18, bold=True)
            self._small_font = pygame.font.SysFont("segoeui", 15, bold=True)
            self._title_font = pygame.font.SysFont("segoeui", 24, bold=True)
            self._mono_font = pygame.font.SysFont("consolas", 16, bold=True)

        cell_size = max(28, min(76, 532 // max(env.grid_rows, env.grid_cols)))
        # Cell contents are drawn inside rect.inflate(-9, -9); icon geometry is
        # defined at this size and scaled so the legend reuses the same drawers.
        icon_ref_size = 67
        margin = 24
        header_height = 72
        side_panel_width = 352
        axis_gutter = 24
        grid_width = env.grid_cols * cell_size
        map_width = max(440, grid_width)
        grid_height = env.grid_rows * cell_size
        width = margin * 3 + axis_gutter + map_width + side_panel_width
        # Keep clear breathing room between the two-line dirt scale labels and
        # the controller status at the bottom of the side panel.
        panel_height = 720
        height = margin * 2 + header_height + axis_gutter + max(grid_height + 102, panel_height)
        surface = pygame.Surface((width, height), pygame.SRCALPHA)
        surface.fill((246, 247, 249))

        state = env._current_state
        robot_progress = float(np.clip(robot_progress, 0.0, 1.0))
        ui_progress = float(np.clip(ui_progress, 0.0, 1.0))
        boom_phase = float(np.clip(boom_phase, 0.0, 1.0))
        collision_phase = float(np.clip(collision_phase, 0.0, 1.0))
        colors = {
            "bg": (235, 239, 245),
            "board": (246, 248, 251),
            "tile": (255, 255, 255),
            "tile_alt": (249, 250, 252),
            "tile_seen": (225, 239, 255),
            "grid": (198, 208, 222),
            "text": (17, 24, 39),
            "muted": (67, 79, 97),
            "subtle": (148, 163, 184),
            "dock": (211, 239, 220),
            "dock_line": (34, 113, 74),
            "robot": (38, 46, 56),
            "robot_dark": (12, 18, 25),
            # Reversed magma samples: low dirt is yellow and the highest level is
            # purple.  A soft matching cell tint preserves the map's colour at a
            # glance, while dot density conveys the discrete level.
            "dirt_1": (220, 166, 26),
            "dirt_1_bg": (247, 205, 69),
            "dirt_2": (199, 55, 62),
            "dirt_2_bg": (222, 78, 79),
            "dirt_3": (81, 18, 124),
            "dirt_3_bg": (112, 49, 150),
            "clean": (255, 255, 255),
            "obstacle": (67, 73, 80),
            "obstacle_dot": (71, 85, 105),
            "panel": (255, 255, 255),
            "panel_soft": (248, 250, 252),
            "panel_line": (220, 227, 236),
            "battery": (30, 170, 91),
            "warning": (217, 119, 6),
            "danger": (220, 38, 38),
            "accent": (43, 100, 179),
            "accent_soft": (228, 239, 253),
            # Blue denotes an information boundary rather than map state, so it
            # does not compete with the yellow-to-purple dirt scale.
            "observation": (45, 105, 170),
        }

        def draw_shadow(rect, radius=14, offset=(0, 4), alpha=30):
            shadow = pygame.Surface((rect.width + 10, rect.height + 10), pygame.SRCALPHA)
            shadow_rect = pygame.Rect(5 + offset[0], 5 + offset[1], rect.width, rect.height)
            pygame.draw.rect(shadow, (15, 23, 42, alpha), shadow_rect, border_radius=radius)
            surface.blit(shadow, (rect.left - 5, rect.top - 5))

        def draw_text(text, pos, color=None, font=None, max_width=None):
            font = font or self._small_font
            color = color or colors["text"]
            label = font.render(text, True, color)
            if max_width is not None and label.get_width() > max_width:
                size = (max_width, max(1, round(label.get_height() * max_width / label.get_width())))
                label = pygame.transform.smoothscale(label, size)
            surface.blit(label, pos)

        def draw_centered_text(text, rect, color=None, font=None):
            font = font or self._small_font
            color = color or colors["text"]
            label = font.render(text, True, color)
            surface.blit(label, label.get_rect(center=rect.center))

        def draw_card(rect, title, value, value_color=None, value_y_offset=31):
            pygame.draw.rect(surface, colors["panel_soft"], rect, border_radius=6)
            pygame.draw.rect(surface, colors["panel_line"], rect, width=1, border_radius=6)
            draw_text(title, (rect.left + 12, rect.top + 8), colors["muted"], max_width=rect.width - 24)
            draw_text(value, (rect.left + 12, rect.top + value_y_offset), value_color or colors["text"], self._font, max_width=rect.width - 24)

        def draw_section_label(text, y_pos):
            draw_text(text, (panel.left + 18, y_pos), colors["text"], self._font)
            pygame.draw.line(
                surface,
                colors["panel_line"],
                (panel.left + 18, y_pos + 27),
                (panel.right - 18, y_pos + 27),
                1,
            )

        def draw_pill(rect, text, fill, color):
            pygame.draw.rect(surface, fill, rect, border_radius=rect.height // 2)
            draw_centered_text(text, rect, color, self._small_font)

        def offset(value, rect):
            return int(round(value * rect.width / icon_ref_size))

        def scaled(value, rect, minimum=1):
            return max(minimum, offset(value, rect))

        def draw_battery(center, body_width, outline=None, fill=None):
            outline = outline or colors["dock_line"]
            fill = fill or colors["battery"]
            body_width = max(10, int(body_width))
            body_height = max(6, int(body_width * 0.58))
            nub_width = max(2, int(body_width * 0.12))
            nub_height = max(3, int(body_height * 0.44))
            line = max(1, int(round(body_width / 16)))
            body = pygame.Rect(0, 0, body_width, body_height)
            body.center = (center[0] - nub_width // 2, center[1])
            nub = pygame.Rect(body.right - 1, 0, nub_width + 1, nub_height)
            nub.centery = body.centery
            corner = max(2, body_height // 5)
            pygame.draw.rect(
                surface,
                outline,
                nub,
                border_top_right_radius=max(1, nub_width // 2),
                border_bottom_right_radius=max(1, nub_width // 2),
            )
            pygame.draw.rect(surface, (255, 255, 255), body, border_radius=corner)
            pygame.draw.rect(surface, outline, body, width=line, border_radius=corner)
            charge = body.inflate(-4 * line, -4 * line)
            pygame.draw.rect(surface, fill, charge, border_radius=max(1, corner - line))
            bolt_box = pygame.Rect(0, 0, int(charge.height * 0.72), charge.height)
            bolt_box.center = charge.center
            bolt = [(0.62, 0.0), (0.12, 0.58), (0.46, 0.58), (0.36, 1.0), (0.88, 0.40), (0.54, 0.40)]
            pygame.draw.polygon(
                surface,
                (255, 255, 255),
                [(bolt_box.left + fx * bolt_box.width, bolt_box.top + fy * bolt_box.height) for fx, fy in bolt],
            )

        def draw_dock(rect, occupied=False):
            radius = scaled(9, rect, 3)
            pygame.draw.rect(surface, colors["dock"], rect, border_radius=radius)
            pygame.draw.rect(surface, colors["dock_line"], rect, width=scaled(2, rect), border_radius=radius)
            center = (rect.centerx, rect.centery - scaled(5, rect))
            draw_battery(center, rect.width * 0.58)
            if rect.width >= 50 and not occupied:
                draw_centered_text("DOCK", pygame.Rect(rect.left, rect.bottom - 20, rect.width, 18), colors["dock_line"])

        def draw_dock_badge(rect):
            # Keeps the charging station recognisable while the robot covers it.
            if rect.width < 40:
                draw_battery((rect.right - 5, rect.top + 5), 10)
                return
            badge = pygame.Rect(rect.left, rect.bottom - 19, rect.width, 20)
            pygame.draw.rect(surface, (255, 255, 255), badge, border_radius=4)
            pygame.draw.rect(surface, colors["dock_line"], badge, width=1, border_radius=4)
            draw_battery((badge.left + 11, badge.centery), 14)
            draw_text("DOCK", (badge.left + 23, badge.top + 1), colors["dock_line"], max_width=badge.width - 26)

        def draw_obstacle(rect):
            pygame.draw.rect(surface, colors["obstacle"], rect, border_radius=scaled(9, rect, 3))
            inset = scaled(16, rect, 4)
            marker = rect.inflate(-2 * inset, -2 * inset)
            pygame.draw.line(surface, colors["panel_line"], marker.topleft, marker.bottomright, scaled(3, rect))
            pygame.draw.line(surface, colors["panel_line"], marker.topright, marker.bottomleft, scaled(3, rect))

        def draw_robot(rect, shadow=True, center_override=None):
            center = center_override or rect.center
            radius = scaled(16, rect, 4)
            if shadow:
                pygame.draw.circle(surface, (145, 158, 178), (center[0] + 2, center[1] + 4), radius + 3)
            pygame.draw.circle(surface, (224, 230, 236), center, radius + scaled(4, rect))
            pygame.draw.circle(surface, colors["robot"], center, radius)
            pygame.draw.circle(surface, colors["robot_dark"], center, radius, width=scaled(3, rect))
            pygame.draw.circle(surface, (242, 246, 250), center, scaled(5, rect, 2))

        def draw_boom(rect, phase=1.0):
            center = rect.center
            scale = 0.92 + 0.22 * np.sin(np.pi * phase)
            rect = rect.inflate(int(rect.width * (scale - 1.0)), int(rect.height * (scale - 1.0)))
            burst = [
                (center[0], rect.top + 1),
                (center[0] + 9, center[1] - 15),
                (rect.right - 3, center[1] - 12),
                (center[0] + 16, center[1]),
                (rect.right - 1, center[1] + 13),
                (center[0] + 7, center[1] + 12),
                (center[0], rect.bottom - 1),
                (center[0] - 8, center[1] + 12),
                (rect.left + 1, center[1] + 13),
                (center[0] - 16, center[1]),
                (rect.left + 3, center[1] - 12),
                (center[0] - 9, center[1] - 15),
            ]
            alpha_ring = max(30, int(150 * (1.0 - phase)))
            pulse = pygame.Surface((rect.width + 34, rect.height + 34), pygame.SRCALPHA)
            pygame.draw.circle(pulse, (239, 68, 68, alpha_ring), (pulse.get_width() // 2, pulse.get_height() // 2), rect.width // 2 + int(16 * phase))
            surface.blit(pulse, (center[0] - pulse.get_width() // 2, center[1] - pulse.get_height() // 2))
            pygame.draw.circle(surface, (248, 113, 113), center, rect.width // 2)
            pygame.draw.polygon(surface, (239, 68, 68), burst)
            pygame.draw.polygon(surface, (255, 214, 10), [p for index, p in enumerate(burst) if index % 2 == 0])
            pygame.draw.circle(surface, (255, 255, 255), center, max(12, rect.width // 5))
            draw_centered_text("BOOM", pygame.Rect(rect.left - 4, center[1] - 10, rect.width + 8, 22), colors["danger"], self._mono_font)

        def draw_collision(rect, phase=1.0):
            center = rect.center
            ring_radius = 12 + int(18 * phase)
            alpha = max(35, int(190 * (1.0 - phase)))
            ring = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
            pygame.draw.circle(ring, (220, 38, 38, alpha), (rect.width // 2, rect.height // 2), ring_radius, width=4)
            surface.blit(ring, rect.topleft)
            jitter = int(4 * np.sin(phase * np.pi * 6))
            spark_color = (255, 214, 10)
            for angle in range(0, 360, 45):
                rad = np.deg2rad(angle)
                inner = (
                    center[0] + int(np.cos(rad) * (8 + jitter)),
                    center[1] + int(np.sin(rad) * (8 + jitter)),
                )
                outer = (
                    center[0] + int(np.cos(rad) * (18 + 10 * phase)),
                    center[1] + int(np.sin(rad) * (18 + 10 * phase)),
                )
                pygame.draw.line(surface, spark_color, inner, outer, width=3)
            badge = pygame.Rect(0, 0, 48, 20)
            badge.center = (center[0], center[1] - 24)
            pygame.draw.rect(surface, (254, 242, 242), badge, border_radius=10)
            pygame.draw.rect(surface, colors["danger"], badge, width=1, border_radius=10)
            draw_centered_text("BUMP", badge, colors["danger"], self._mono_font)

        def draw_legend_marker(rect, kind):
            # Reuse the grid drawers at legend size so each icon matches the board exactly.
            if kind == "dock":
                draw_dock(rect)
            elif kind == "robot":
                draw_dirt(rect, 0)
                draw_robot(rect, shadow=False)
            elif kind == "obstacle":
                draw_obstacle(rect)
            else:
                draw_dirt(rect, {"clean": 0, "dirt_1": 1, "dirt_2": 2, "dirt_3": 3}[kind])
            if kind != "dock":
                pygame.draw.rect(surface, colors["grid"], rect, width=1, border_radius=scaled(10, rect, 3))

        def draw_dirt_tint(rect, end_color, radius):
            """A saturated Magma-inspired cell fill, clipped to rounded corners."""
            gradient = pygame.Surface(rect.size, pygame.SRCALPHA)
            # Preserve enough contrast for the dots while making level differences
            # clear from the full-map view.  The lower edge carries the true level
            # colour, echoed again by the legend swatches.
            start_color = tuple(round(255 - (255 - channel) * 0.42) for channel in end_color)
            for y in range(rect.height):
                amount = y / max(rect.height - 1, 1)
                amount = amount ** 0.85
                color = tuple(round(a + (b - a) * amount) for a, b in zip(start_color, end_color))
                pygame.draw.line(gradient, color, (0, y), (rect.width, y))
            mask = pygame.Surface(rect.size, pygame.SRCALPHA)
            pygame.draw.rect(mask, (255, 255, 255, 255), mask.get_rect(), border_radius=radius)
            gradient.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
            surface.blit(gradient, rect.topleft)

        def draw_dirt(rect, level, intensity=None):
            intensity = max(0., min(1., level / 3. if intensity is None else intensity))
            stops = [(255,255,255),(247,205,69),(222,78,79),(112,49,150)]
            z = intensity * 3
            j = min(int(z),2)
            background = tuple(round(a+(b-a)*(z-j)) for a,b in zip(stops[j],stops[j+1]))
            pygame.draw.rect(surface, background, rect, border_radius=scaled(10, rect, 3))
            if intensity <= 0:
                return
            # Fixed dot pattern; only opacity encodes continuous dirt amount.
            alpha = round(255 * (.15 + .85 * intensity))
            overlay = pygame.Surface(rect.size, pygame.SRCALPHA)
            for dx, dy in [(-16,-15),(-3,-17),(11,-13),(-11,-6),(4,-3),
                           (18,1),(-18,8),(-5,10),(9,12),(1,19)]:
                pygame.draw.circle(overlay, (0,0,0,alpha),
                    (rect.width//2+offset(dx,rect),rect.height//2+offset(dy,rect)),scaled(3,rect,2))
            surface.blit(overlay,rect.topleft)

        def draw_dirt_scale(rect):
            """Use the same heatmap and black dot opacity as grid cells."""
            for index in range(4):
                x = rect.left + round(index * (rect.width - 1) / 3)
                draw_dirt(pygame.Rect(x-14,rect.top,28,28),index)

        def draw_tile(pos, rect):
            pygame.draw.rect(surface, (214, 223, 235), rect.move(1, 2), border_radius=11)
            base_color = colors["tile_alt"] if (pos[0] + pos[1]) % 2 == 0 else colors["tile"]
            pygame.draw.rect(surface, base_color, rect, border_radius=11)
            inner = rect.inflate(-9, -9)
            if pos == env._previous_robot_pos and pos != state.robot_pos:
                pygame.draw.rect(surface, colors["tile_seen"], inner, border_radius=10)
            if pos == env.dock_pos:
                draw_dock(inner, occupied=pos == state.robot_pos)
            elif pos in set(state.obstacles):
                draw_obstacle(inner)
            else:
                dirt_value = float(state.dirt[env.cell_to_idx[pos]])
                if env.dirt_mode == "continuous":
                    level = (0 if dirt_value <= 0.0 else 1 if dirt_value < 0.4 * env.dmax
                             else 2 if dirt_value < 0.8 * env.dmax else 3)
                else:
                    level = int(dirt_value)
                draw_dirt(inner, level, dirt_value/(env.dmax if env.dirt_mode == 'continuous' else 3.))
            if (pos[0] - state.robot_pos[0], pos[1] - state.robot_pos[1]) in env.LOCAL_OFFSETS:
                # A light information tint keeps the 3x3 field visible without
                # obscuring the dirt-scale colours underneath it.
                tint = pygame.Surface(inner.size, pygame.SRCALPHA)
                tint.fill((*colors["observation"], 14))
                surface.blit(tint, inner.topleft)
            pygame.draw.rect(surface, colors["grid"], rect, width=1, border_radius=11)
            robot_is_interpolating = (
                env._previous_robot_pos is not None
                and env._previous_robot_pos != state.robot_pos
                and not env._last_manual_reset
                and robot_progress < 0.999
            )
            if pos == state.robot_pos:
                pygame.draw.rect(surface, colors["accent"], rect.inflate(-4, -4), width=3, border_radius=12)
                if not robot_is_interpolating:
                    draw_robot(inner)
                    if pos == env.dock_pos:
                        draw_dock_badge(inner)

        grid_left = margin + axis_gutter
        grid_top = margin + header_height + axis_gutter
        panel_left = grid_left + map_width + margin

        def cell_rect(pos):
            row, col = pos
            return pygame.Rect(
                grid_left + (col - 1) * cell_size,
                grid_top + (row - 1) * cell_size,
                cell_size,
                cell_size,
            )

        def draw_dashed_rect(rect, color, dash=10, gap=6):
            for x in range(rect.left, rect.right, dash + gap):
                for y in (rect.top, rect.bottom):
                    pygame.draw.line(surface, color, (x, y), (min(x + dash, rect.right), y), 2)
            for y in range(rect.top, rect.bottom, dash + gap):
                for x in (rect.left, rect.right):
                    pygame.draw.line(surface, color, (x, y), (x, min(y + dash, rect.bottom)), 2)

        draw_text("CleaningRobots-v0", (margin, 11), colors["text"], self._title_font)
        draw_text("Full map", (margin, 49), colors["muted"], self._small_font)
        dirt_mode = "DYNAMIC DIRT" if np.any(env.rho[:3] > 0) else "STATIC DIRT"
        mode_rect = pygame.Rect(margin + 94, 45, 140, 24)
        draw_pill(mode_rect, dirt_mode, colors["accent_soft"], colors["accent"])
        draw_text(env.render_layout, (margin, 78), colors["muted"])

        grid_bg = pygame.Rect(grid_left - 2, grid_top - 2, grid_width + 4, grid_height + 4)
        draw_shadow(grid_bg, radius=16, alpha=24)
        pygame.draw.rect(surface, colors["board"], grid_bg, border_radius=16)
        pygame.draw.rect(surface, colors["panel_line"], grid_bg, width=1, border_radius=16)
        for col in range(1, env.grid_cols + 1):
            label_rect = pygame.Rect(cell_rect((1, col)).left, grid_top - axis_gutter, cell_size, axis_gutter)
            draw_centered_text(str(col), label_rect, colors["muted"], self._mono_font)
        for row in range(1, env.grid_rows + 1):
            label_rect = pygame.Rect(grid_left - axis_gutter, cell_rect((row, 1)).top, axis_gutter, cell_size)
            draw_centered_text(str(row), label_rect, colors["muted"], self._mono_font)
        for row in range(1, env.grid_rows + 1):
            for col in range(1, env.grid_cols + 1):
                rect = cell_rect((row, col))
                draw_tile((row, col), rect)
                if env._last_boom_pos == (row, col):
                    draw_boom(rect.inflate(-12, -12), boom_phase)

        if env._last_move_case == "bump" and env._last_collision_pos is not None:
            collision_pos = env._last_collision_pos
            if env._is_inside(collision_pos):
                collision_rect = cell_rect(collision_pos).inflate(-10, -10)
            else:
                current_rect = cell_rect(state.robot_pos).inflate(-10, -10)
                collision_rect = current_rect.copy()
                target = collision_pos
                if target[0] < 1:
                    collision_rect.centery = current_rect.top + 4
                elif target[0] > env.grid_rows:
                    collision_rect.centery = current_rect.bottom - 4
                elif target[1] < 1:
                    collision_rect.centerx = current_rect.left + 4
                elif target[1] > env.grid_cols:
                    collision_rect.centerx = current_rect.right - 4
            draw_collision(collision_rect, collision_phase)

        if (
            env._previous_robot_pos is not None
            and env._previous_robot_pos != state.robot_pos
            and not env._last_manual_reset
            and robot_progress < 0.999
        ):
            start_rect = cell_rect(env._previous_robot_pos).inflate(-9, -9)
            end_rect = cell_rect(state.robot_pos).inflate(-9, -9)
            start_center = start_rect.center
            end_center = end_rect.center
            moving_center = (
                int(start_center[0] + (end_center[0] - start_center[0]) * robot_progress),
                int(start_center[1] + (end_center[1] - start_center[1]) * robot_progress),
            )
            pygame.draw.line(surface, colors["accent_soft"], start_center, end_center, width=8)
            pygame.draw.line(surface, colors["accent"], start_center, moving_center, width=3)
            draw_robot(end_rect, center_override=moving_center)

        # The same offsets define the nine local status features, including self.
        row, col = state.robot_pos
        visible = [(row + dr, col + dc) for dr, dc in env.LOCAL_OFFSETS
                   if env._is_inside((row + dr, col + dc))]
        view_rect = cell_rect(visible[0]).copy()
        for pos in visible[1:]:
            view_rect.union_ip(cell_rect(pos))
        draw_dashed_rect(view_rect.inflate(-4, -4), colors["observation"], dash=9, gap=5)
        footer_y = grid_top + grid_height + 22
        draw_dashed_rect(pygame.Rect(grid_left, footer_y, 30, 20), colors["observation"], 6, 4)
        draw_text("Local observation (3 x 3)", (grid_left + 42, footer_y + 1), colors["observation"], self._font)
        draw_text("Robot cell + 8 neighbors", (grid_left + 42, footer_y + 30), colors["muted"])
        draw_text("Outside-grid neighbors: blocked", (grid_left + 42, footer_y + 54), colors["muted"])

        panel = pygame.Rect(panel_left, grid_top, side_panel_width, height - grid_top - margin)
        pygame.draw.rect(surface, colors["panel"], panel, border_radius=6)
        pygame.draw.rect(surface, colors["panel_line"], panel, width=1, border_radius=6)

        total_dirt = int(sum(state.dirt))
        dirty_cells = sum(level > 0 for level in state.dirt)
        shown_battery = state.battery
        shown_step_count = env._step_count
        if env._previous_battery is not None:
            shown_battery = env._previous_battery + (state.battery - env._previous_battery) * ui_progress
        if env._previous_step_count is not None:
            shown_step_count = env._previous_step_count + (env._step_count - env._previous_step_count) * ui_progress
        battery_ratio = shown_battery / max(env.battery_capacity, 1)
        battery_color = colors["battery"] if battery_ratio > 0.25 else colors["danger"]
        reward_color = colors["battery"] if env._last_reward >= 0 else colors["danger"]
        action_label = env.ACTION_LABELS.get(env._last_action_name, "Reset")

        y = panel.top + 18
        draw_section_label("Run Status", y)
        is_bump = env._last_move_case == "bump"
        mode_label = ("RESET" if env._last_manual_reset else "BUMP" if is_bump
                      else "HORIZON" if env._step_count >= env._max_steps
                      else "ACTIVE" if env._last_action_name else "READY")
        mode_fill = (254, 242, 242) if env._last_manual_reset or is_bump else (236, 253, 245)
        mode_color = colors["danger"] if env._last_manual_reset or is_bump else colors["battery"]
        draw_pill(pygame.Rect(panel.right - 100, y - 1, 80, 22), mode_label, mode_fill, mode_color)
        y += 44

        draw_text("Battery", (panel.left + 18, y), colors["muted"])
        draw_text(f"{int(round(shown_battery))}/{env.battery_capacity}", (panel.right - 88, y), battery_color, self._mono_font)
        battery_rect = pygame.Rect(panel.left + 18, y + 23, side_panel_width - 36, 12)
        pygame.draw.rect(surface, (226, 232, 240), battery_rect, border_radius=4)
        fill_rect = battery_rect.copy()
        fill_rect.width = max(0, min(battery_rect.width, int(battery_rect.width * battery_ratio)))
        if fill_rect.width:
            pygame.draw.rect(surface, battery_color, fill_rect, border_radius=4)
        y += 50

        card_width = (side_panel_width - 58) // 2
        action_color = colors["danger"] if is_bump else colors["accent"]
        draw_card(pygame.Rect(panel.left + 18, y, card_width, 56), "Last Action", action_label, action_color)
        draw_card(
            pygame.Rect(panel.left + 40 + card_width, y, card_width, 56),
            "Position (row, col)",
            f"{state.robot_pos[0]}, {state.robot_pos[1]}",
        )
        y += 66
        draw_card(pygame.Rect(panel.left + 18, y, card_width, 56), "Dirty cells", str(dirty_cells), colors["warning"])
        draw_card(pygame.Rect(panel.left + 40 + card_width, y, card_width, 56), "Total dirt level", str(total_dirt), colors["warning"])
        y += 66
        draw_card(pygame.Rect(panel.left + 18, y, card_width, 56), "Last Reward", f"{env._last_reward:.1f}", reward_color)
        draw_card(
            pygame.Rect(panel.left + 40 + card_width, y, card_width, 56),
            "Step",
            f"{int(round(shown_step_count))}/{env._max_steps}",
            colors["text"],
        )
        y += 66

        draw_card(
            pygame.Rect(panel.left + 18, y, side_panel_width - 36, 56),
            "Episode Return",
            f"{env._episode_return:.1f}",
            colors["accent"],
        )
        y += 66
        draw_section_label("Map Key", y)
        y += 42

        legend_items = [
            ("Charging dock", "dock"),
            ("Robot", "robot"),
            ("Obstacle", "obstacle"),
        ]
        legend_col_width = (side_panel_width - 54) // 2
        for index, (label, kind) in enumerate(legend_items):
            col = index % 2
            row = index // 2
            item_x = panel.left + 18 + col * legend_col_width
            item_y = y + row * 46
            icon_rect = pygame.Rect(item_x, item_y - 9, 38, 38)
            draw_legend_marker(icon_rect, kind)
            draw_text(label, (item_x + 44, item_y + 1), colors["text"], max_width=legend_col_width - 48)

        dirt_key_y = y + 96
        key_left = panel.left + 18
        key_width = side_panel_width - 36
        draw_text("Dirt intensity", (key_left, dirt_key_y), colors["text"], self._font)
        draw_text("Heatmap + black dots: faint to opaque", (key_left, dirt_key_y + 23), colors["muted"], max_width=key_width)
        # Inset the heatmap so endpoint labels can be centred on their tick.
        dirt_scale_rect = pygame.Rect(key_left + 32, dirt_key_y + 45, key_width - 64, 28)
        draw_dirt_scale(dirt_scale_rect)
        dirt_labels = [("Clean", ""), ("Low", ""), ("Medium", ""), ("High", "")]
        label_width = 82
        for index, (label, level) in enumerate(dirt_labels):
            label_center = dirt_scale_rect.left + round(index * (dirt_scale_rect.width - 1) / 3)
            label_rect = pygame.Rect(
                label_center - label_width // 2,
                dirt_scale_rect.bottom + 8,
                label_width,
                32,
            )
            if label:
                draw_centered_text(label, pygame.Rect(label_rect.left, label_rect.top, label_rect.width, 16), colors["muted"], self._small_font)
            draw_centered_text(level, pygame.Rect(label_rect.left, label_rect.top + 15, label_rect.width, 17), colors["text"] if label else colors["muted"], self._small_font)

        status_y = panel.bottom - 76
        draw_text("Controller", (panel.left + 18, status_y), colors["muted"])
        draw_text(env.render_source, (panel.left + 18, status_y + 22), colors["text"], self._font, max_width=side_panel_width - 36)
        status = "Low battery" if battery_ratio <= 0.25 else "At charging dock" if state.robot_pos == env.dock_pos else "Away from dock"
        draw_text(status, (panel.left + 18, status_y + 46), battery_color)

        if show_home:
            ticks = pygame.time.get_ticks()
            overlay = pygame.Surface((width, height), pygame.SRCALPHA)
            overlay.fill((15, 23, 42, 172))
            surface.blit(overlay, (0, 0))
            home = pygame.Rect(0, 0, 530, 300)
            home.center = (width // 2, height // 2)
            draw_shadow(home, radius=24, alpha=45)
            pygame.draw.rect(surface, (248, 250, 252), home, border_radius=22)
            pygame.draw.rect(surface, colors["panel_line"], home, width=1, border_radius=22)

            logo_center = (home.left + 96, home.top + 92)
            pulse = 1.0 + 0.08 * np.sin(ticks / 180.0)
            logo_rect = pygame.Rect(0, 0, int(88 * pulse), int(88 * pulse))
            logo_rect.center = logo_center
            pygame.draw.circle(surface, (219, 234, 254), logo_center, logo_rect.width // 2)
            pygame.draw.circle(surface, colors["robot"], logo_center, max(24, logo_rect.width // 3))
            pygame.draw.circle(surface, (255, 255, 255), logo_center, max(8, logo_rect.width // 9))
            pygame.draw.circle(surface, colors["robot_dark"], logo_center, max(24, logo_rect.width // 3), width=4)
            for angle in range(0, 360, 45):
                rad = np.deg2rad(angle + ticks / 20.0)
                dot = (
                    int(logo_center[0] + np.cos(rad) * 62),
                    int(logo_center[1] + np.sin(rad) * 62),
                )
                pygame.draw.circle(surface, colors["accent"], dot, 3)

            draw_text("Cleaning Robot Simulation", (home.left + 170, home.top + 62), colors["text"], self._title_font)
            draw_text("Loading policy rollout...", (home.left + 172, home.top + 96), colors["muted"], self._font)
            draw_pill(pygame.Rect(home.left + 172, home.top + 130, 118, 26), dirt_mode, colors["accent_soft"], colors["accent"])

            bar = pygame.Rect(home.left + 170, home.top + 182, 300, 16)
            pygame.draw.rect(surface, (226, 232, 240), bar, border_radius=8)
            wave = 0.5 + 0.5 * np.sin(ticks / 260.0)
            fill = bar.copy()
            fill.width = max(18, int(bar.width * (0.35 + 0.55 * wave)))
            pygame.draw.rect(surface, colors["accent"], fill, border_radius=8)

            for i in range(18):
                px = home.left + 48 + ((i * 43 + ticks // 14) % (home.width - 96))
                py = home.bottom - 48 - int(18 * np.sin((ticks / 210.0) + i))
                pygame.draw.circle(surface, (148, 163, 184), (px, py), 2 + (i % 3))

        return np.transpose(pygame.surfarray.array3d(surface), axes=(1, 0, 2))

    def render(self, env):
        if env.render_mode is None:
            return None
        if env.render_mode == "ansi":
            return self._render_ansi(env)

        if env.render_mode == "human":
            pygame = self._load_pygame()
            show_home = env._step_count == 0 and env._last_action_name is None
            final_frame = self._render_frame(
                env,
                robot_progress=1.0,
                ui_progress=1.0,
                boom_phase=1.0,
                collision_phase=1.0,
                show_home=show_home,
            )
            if self._window is None:
                frame_width, frame_height = final_frame.shape[1], final_frame.shape[0]
                pygame.display.init()
                desktop_width, desktop_height = pygame.display.get_desktop_sizes()[0]
                # Shrink to fit the screen, leaving room for the title bar and taskbar.
                scale = min(1.0, (desktop_width - 40) / frame_width, (desktop_height - 110) / frame_height)
                self._window_size = (int(frame_width * scale), int(frame_height * scale))
                os.environ.setdefault(
                    "SDL_VIDEO_WINDOW_POS", f"{max(0, (desktop_width - self._window_size[0]) // 2)},40"
                )
                self._window = pygame.display.set_mode(self._window_size)
                pygame.display.set_caption("CleaningRobots")
            if self._clock is None:
                self._clock = pygame.time.Clock()

            animate_move = (
                env._previous_robot_pos is not None
                and env._current_state is not None
                and env._previous_robot_pos != env._current_state.robot_pos
                and not env._last_manual_reset
            )
            animate_ui = env._previous_battery is not None or env._previous_step_count is not None
            if show_home:
                progress_values = tuple(i / 36 for i in range(1, 37))
            elif env._last_manual_reset:
                progress_values = tuple(i / 18 for i in range(1, 19))
            elif env._last_move_case == "bump":
                progress_values = tuple(i / 14 for i in range(1, 15))
            elif animate_move or animate_ui:
                progress_values = (0.18, 0.36, 0.58, 0.78, 1.0)
            else:
                progress_values = (1.0,)
            for progress in progress_values:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.close()
                        return None
                if show_home:
                    frame = self._render_frame(
                        env,
                        robot_progress=1.0,
                        ui_progress=1.0,
                        boom_phase=1.0,
                        collision_phase=1.0,
                        show_home=True,
                    )
                elif progress >= 0.999:
                    frame = final_frame
                else:
                    frame = self._render_frame(
                        env,
                        robot_progress=progress,
                        ui_progress=progress,
                        boom_phase=progress,
                        collision_phase=progress,
                        show_home=False,
                    )
                surface = pygame.surfarray.make_surface(np.transpose(frame, axes=(1, 0, 2)))
                if surface.get_size() != self._window_size:
                    surface = pygame.transform.smoothscale(surface, self._window_size)
                self._window.blit(surface, (0, 0))
                pygame.display.flip()
                self._clock.tick(30 if show_home or env._last_manual_reset or env._last_move_case == "bump" else max(24, env.metadata["render_fps"]))
            return None
        if env.render_mode == "rgb_array":
            return self._render_frame(env)
        return None

    def close(self) -> None:
        if self._pygame is not None:
            if self._window is not None:
                self._pygame.display.quit()
            self._pygame.quit()
        self._window = None
        self._window_size = None
        self._clock = None
        self._font = None
        self._small_font = None
        self._title_font = None
        self._mono_font = None
        self._pygame = None
