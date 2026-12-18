// Gatoino smart cat laser: flat tilting case
// ---------------------------------------------------------------------------
// One OpenSCAD file for every printed part. Pick a part on the command line:
//   openscad -D 'part="shell"' -o shell.stl gatoino_case.scad
// Parts: shell, console, floor, base, knob_d, knob_knurled, tilt_wheel,
//        scanner_frame, rotor_a, rotor_b, servo_gear (print two)
// Previews only: assembly, cutaway, section, parts, scanner
//
// The toy lies flat on a base that can take suction cups in its corners. The
// body (shell + console + floor) hinges on the base along its front edge. A
// thumbwheel on the left side turns a nut on an M6 bolt whose head is captured
// in a slot in the base, so the body's back rises (0 to 35 degrees) and the
// laser and camera aim down at the floor in front of the toy.
//
// The Gatoino v4 hat, with the Cubie A7Z under it and the 4" touchscreen on
// top, sits tilted 20 degrees toward you under the console: a separate cover
// that frames the screen and the knob together, like the display on a Prusa
// MK4. The front bay holds the laser scanner (gatoino_scanner.scad, drawn from
// scratch for the original kit's mirrors, servos and diode) behind the kit's
// 84 x 42 mm acrylic window, and a Radxa Camera 4K.
//
// Body coordinates: X to your right, Y away from you (toward the cat), Z up.
// The bay top is at Z = 23.5, the bottom of the body at Z = -23.
// Hat coordinates (used for the hat stack and the console): the hat's centre
// at x = y = 0 with y toward its J8 edge (toward the cat), z = 0 on its top
// copper. to_con() puts hat coordinates into the body. All sizes in mm.
// ---------------------------------------------------------------------------

part = "assembly";
$fn = 48;
tilt = 18;              // assembly preview only: body tilt in degrees
eps = 0.01;

include <gatoino_scanner.scad>

// ------------------------------------------------------------------ body box
wall      = 2.4;
skin      = 2.0;                    // top face thickness
in_x      = 76.25;                  // hat half width 75.25 + 1 mm
out_x     = in_x + wall;            // 78.65
y_bi      = -60.5;                  // back wall, inside
y_bo      = y_bi - wall;
y_fi      = 99.3;                   // front wall, inside
y_fo      = y_fi + wall;            // 101.7
z_top     = 23.5;                   // top of the front bay
z_top_in  = z_top - skin;           // 21.5
floor_t   = 3.5;
z_bot     = -23;                    // bottom of the body
z_floor   = z_bot + floor_t;        // -19.5, top of the floor plate
r_out     = 6;                      // plan-view corner radius
fit       = 0.3;                    // clearance floor plate <-> walls

// ------------------------------------------------------------------ hat stack (hat coordinates)
hat_holes   = [[-71.75, 35], [71.75, 35], [-71.75, -35], [71.75, -35]];
glass_top   = 16.65;    // MSP4021: socket 8.5 + header 2.5 + PCB 1.6 + tape 0.5 + LCD/touch 3.55
glass_gap   = 0.8;      // air between bezel and touch panel
win_c       = [-13.13, 4.37];        // centre of the active area
win         = [86, 58];              // visible opening (active area 83.52 x 55.68)
enc_c       = [64.19, 4.37];         // EC11 shaft
usbc_c      = [-19.5, 1.6];          // J2 (USB-C power in): y, z centre on the hat's right edge
a7z         = [3.25, -38.7, 68.25, -8.7];   // Cubie A7Z outline under the hat
scr_pcb     = [-69.25, -26.5, 38.79, 35.24];  // MSP402x PCB outline, x0 y0 x1 y1 (bottom at z 11)

// ------------------------------------------------------------------ console
con_tilt    = 20;                   // hat and console tilt toward you
con_face    = 23.5;                 // console face above the hat's top copper
con_face_in = con_face - skin;
con_Yo      = -16.5;                // hat centre, body Y (as far back as the back wall allows)
con_lip     = 0.8;                  // the face starts this far above the back wall
con_far     = 41.5;                 // inside of the console's far wall, hat y (hat edge at 38.5)
con_s = sin(con_tilt);  con_c = cos(con_tilt);
con_yb      = (y_bo - con_Yo + con_face * con_s) / con_c;           // hat y where the face meets the back wall
con_Zo      = z_top + con_lip - con_yb * con_s - con_face * con_c;   // hat top copper centre, body Z (~16.2)
module to_con() translate([0, con_Yo, con_Zo]) rotate([con_tilt, 0, 0]) children();
module from_con() rotate([-con_tilt, 0, 0]) translate([0, -con_Yo, -con_Zo]) children();
// body Y where a hat-frame plane y = yh meets the bay top
function con_y_at_top(yh) = let(zh = (z_top - con_Zo - yh * con_s) / con_c) con_Yo + yh * con_c - zh * con_s;
con_hat_far = con_Yo + 38.5 * con_c + 1.6 * con_s;                    // hat's far bottom edge, body Y
con_open_y  = max(con_y_at_top(con_far) - 2.5, con_hat_far + 1);     // far edge of the opening in the bay top (~22)
con_screw_x = 50;                             // two M3 x 10 from inside the bay hold the console down

// ------------------------------------------------------------------ laser scanner
// gatoino_scanner.scad, mirrored so its servos sit on the left; its base
// plate stands on the floor, the beam leaves along +Y at Z = z_floor + sc_zB.
sc_oy     = 85;                     // long mirror axis, body Y
module scanner_place() translate([0, sc_oy, z_floor]) mirror([1, 0, 0]) children();
function scp(p) = [-p[0], sc_oy + p[1]];
beam_z    = z_floor + sc_zB;        // 9.5

// acrylic window: the original kit's 84 x 42 x 2 sheet
acr       = [84, 42, 2];
acr_x0    = -51;                    // shifted left to make room for the camera
acr_y     = [y_fi - 2.3, y_fi];     // slot 2.3 deep against the front wall
beam_win  = [-26, -4, 26, 20];      // opening in the front wall: x0 z0 x1 z1

// ------------------------------------------------------------------ camera: Radxa Camera 4K
// 32 x 32 mm board, M12 lens holder in the middle, 31-pin FPC to the A7Z.
// The board slides down into a cradle on the floor; no screws, so the hole
// pattern doesn't matter.
cam_c     = [57, 2];                // lens centre X, Z
cam_board = 32;
cam_bt    = 1.6;
cam_by    = 80;                     // front face of the board (Y); lens front lands near the front wall
cam_hole  = 17;                     // lens opening, flares 45 degrees outward

// ------------------------------------------------------------------ tilt
hinge_y   = y_fo + 5;               // hinge axis, just in front of the bottom front edge
hinge_z   = z_bot;
hinge_x   = 66;                     // body lugs at +/-[66, 70], base lugs at +/-[70.3, 74.3]
lug_t     = 4;
lug_r     = 4.5;
wheel_d   = 32;
wheel_t   = 8;
wheel_c   = [-out_x - 4 + wheel_d / 2, hinge_y - 32.4];  // rim sticks out 4 mm on the left
wheel_z   = [z_floor + 0.3, z_floor + 0.3 + wheel_t];   // -19.2 .. -11.2
base_t    = 15;
z_base    = z_bot - base_t;          // -38

// ------------------------------------------------------------------ helpers
module rrect(x0, y0, x1, y1, r) {
    r2 = min(r, (x1 - x0) / 2 - eps, (y1 - y0) / 2 - eps);
    hull() for (x = [x0 + r2, x1 - r2], y = [y0 + r2, y1 - r2]) translate([x, y]) circle(r = r2);
}
module box(p0, p1) { translate(p0) cube([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]]); }
// horizontal hole along X with a 45 degree teardrop point, so it prints without
// support; up = +1 points the tip to +Z of the model, -1 to -Z
module teardrop_x(d, l, up = 1) {
    rotate([0, 90, 0]) linear_extrude(l, center = true) rotate(up > 0 ? 90 : -90) hull() {
        circle(d = d);
        translate([0, d / 2 * sqrt(2)]) square(0.01, center = true);
    }
}
module screw_pilot(h) cylinder(d = 2.6, h = h);   // M3 self-tapping into plastic
module plan(x0, y0, x1, y1, r, z0, h) translate([0, 0, z0]) linear_extrude(h) rrect(x0, y0, x1, y1, r);

// ==================================================================== SHELL
module shell_outer() {
    hull() {
        translate([0, 0, z_bot]) linear_extrude(z_top - z_bot - 1.2) rrect(-out_x, y_bo, out_x, y_fo, r_out);
        translate([0, 0, z_top - 1.2]) linear_extrude(1.2) rrect(-out_x + 1.2, y_bo + 1.2, out_x - 1.2, y_fo - 1.2, r_out - 1.2);
    }
}
module shell_cavity() plan(-in_x, y_bi, in_x, y_fi, r_out - wall, z_bot - 1, z_top_in - z_bot + 1);
// the console sits over this opening
module con_opening() plan(-in_x, y_bi, in_x, con_open_y, r_out - wall, z_top_in - 1, skin + 2);

// The hat's two near holes screw into these columns, the two far holes into
// the console. Each column runs square to the hat up to the rim and leans on
// the side wall, so it prints with the shell upside down.
module hat_columns() for (p = hat_holes) if (p[1] < 0) intersection() {
    hull() to_con() {
        translate([p[0], p[1], 0]) cylinder(d = 6.5, h = 40);
        translate([p[0] > 0 ? in_x - 0.1 : -in_x, p[1] - 3.25, 0]) cube([0.1, 6.5, 40]);
    }
    box([-in_x - 1, y_bi - 1, z_floor], [in_x + 1, y_fi, z_top]);
}
module hat_column_holes() for (p = hat_holes) if (p[1] < 0) to_con() translate([p[0], p[1], -1]) screw_pilot(11);

// shell <-> floor screws. The back pair are short posts on the back wall,
// below the hat's near edge, with a 45 degree top so they print upside down.
floor_screws = [[-72.75, y_fi - 3.5], [72.75, 70], [-40, y_bi + 2.5], [40, y_bi + 2.5]];
module floor_columns() for (p = floor_screws) {
    if (p[1] > 0) translate([p[0], p[1], z_floor]) cylinder(d = 6.5, h = z_top_in - z_floor + eps);
    else hull() {
        translate([p[0], p[1], z_floor]) cylinder(d = 6.5, h = -z_floor);
        box([p[0] - 3.25, y_bi - 1, z_floor], [p[0] + 3.25, y_bi, p[1] + 3.25 - y_bi]);
    }
}
module floor_column_holes() for (p = floor_screws) translate([p[0], p[1], z_floor - 1]) screw_pilot(14);

// acrylic window rails: the window slides in from below and stands on the floor
module acrylic_rails() {
    x0 = acr_x0 - 0.3; x1 = acr_x0 + acr[0] + 0.3;
    for (s = [0, 1]) {
        xs = s == 0 ? [x0 - 2.5, x0] : [x1, x1 + 2.5];             // side stop
        xl = s == 0 ? [x0 - 2.5, x0 + 1.5] : [x1 - 1.5, x1 + 2.5];  // lip behind the window
        box([xs[0], acr_y[0] - 2.5, z_floor], [xs[1], y_fi + eps, z_top_in + eps]);
        box([xl[0], acr_y[0] - 2.5, z_floor], [xl[1], acr_y[0], z_top_in + eps]);
    }
}
module acrylic_slot() {
    // groove in the top skin for the window's top edge (window is 42 tall: -19.5 .. 22.5)
    box([acr_x0 - 0.3, acr_y[0], z_floor - 1], [acr_x0 + acr[0] + 0.3, acr_y[1], z_floor + acr[1] + 0.3]);
}
module beam_window() {
    translate([0, y_fi - 1, 0]) rotate([-90, 0, 0]) linear_extrude(wall + 2)
        rrect(beam_win[0], -beam_win[3], beam_win[2], -beam_win[1], 3);     // 2D y becomes -Z
}

// camera: lens opening, and a rib under the bay top that keeps the board down in its cradle
module camera_hole() translate([cam_c[0], y_fi - eps, cam_c[1]]) rotate([-90, 0, 0])
    cylinder(d1 = cam_hole, d2 = cam_hole + 2 * wall + 2 * eps, h = wall + 2 * eps);
module camera_stop() box([cam_c[0] - 12, cam_by - cam_bt, cam_c[1] + cam_board / 2 + 0.4], [cam_c[0] + 12, cam_by, z_top_in + eps]);

// console screws: square to the hat, through the bay top into the console's far wall
module con_screw_axis(d, h0, h1) for (s = [-1, 1])
    to_con() translate([s * con_screw_x, con_far + 0.7, h0]) cylinder(d = d, h = h1 - h0);
module con_screw_holes() intersection() {
    con_screw_axis(3.4, -40, 0);
    box([-out_x, -100, z_floor], [out_x, 200, z_top + eps]);
}

// thumbwheel: trapped between this column (above) and a ring on the floor (below)
module wheel_column() translate([wheel_c[0], wheel_c[1], wheel_z[1] + 0.3]) cylinder(d = 20, h = z_top_in - wheel_z[1] - 0.3 + eps);
module wheel_column_hole() translate([wheel_c[0], wheel_c[1], wheel_z[1]]) cylinder(d = 8, h = z_top_in - wheel_z[1] - 0.6);
module wheel_slot() {
    // opening in the left wall for the rim, plus room around the wheel inside
    translate([wheel_c[0], wheel_c[1], wheel_z[0] - 0.4]) cylinder(d = wheel_d + 2, h = wheel_t + 0.8);
}

// hinge lugs on the body: hang below the front edge, 45 degree top so they print
module body_lug_2d() {
    hull() {
        translate([y_fo - 1.5, hinge_z]) square([1.5, -13 - hinge_z]);
        translate([hinge_y, hinge_z]) circle(r = lug_r);
    }
}
module body_lugs() for (s = [-1, 1]) {
    translate([s > 0 ? hinge_x : -hinge_x - lug_t, 0, 0]) rotate([90, 0, 90]) linear_extrude(lug_t) body_lug_2d();
}
module body_lug_holes() for (s = [-1, 1]) translate([s * (hinge_x + lug_t / 2), hinge_y, hinge_z]) teardrop_x(2.6, lug_t + 2, -1);

// USB-C power into J2 on the hat's right edge, through the right wall
usbc_w = [13.5, 8];
module usbc_cut() to_con() translate([in_x - 3, usbc_c[0] - usbc_w[0] / 2, usbc_c[1] - usbc_w[1] / 2])
    rotate([90, 0, 90]) linear_extrude(wall + 6) rrect(0, 0, usbc_w[0], usbc_w[1], 2);

module back_vents() for (x = [-31.5:7:31.5]) translate([x - 1.5, y_bo - 1, -13]) cube([3, wall + 2, 22]);

module logo() translate([-44, 72, z_top - 0.6]) linear_extrude(1)
    text("GATOINO", size = 7.5, font = "Liberation Sans:style=Bold", halign = "center", valign = "center", spacing = 1.25);

module shell() {
    difference() {
        union() {
            difference() { shell_outer(); shell_cavity(); con_opening(); }
            hat_columns();
            floor_columns();
            acrylic_rails();
            camera_stop();
            wheel_column();
            body_lugs();
        }
        hat_column_holes();
        floor_column_holes();
        acrylic_slot();
        beam_window();
        camera_hole();
        con_screw_holes();
        wheel_slot();
        wheel_column_hole();
        body_lug_holes();
        usbc_cut();
        back_vents();
        logo();
    }
}

// ==================================================================== CONSOLE
// A tilted box over the hat: the face frames the screen and the knob, the far
// wall stands square to the face, the sides continue the shell's side walls.
// Everything here is in hat coordinates inside to_con().
rim_z = glass_top + glass_gap;      // 17.45: stop just above the touch panel
rim_w = con_face_in - rim_z + 0.7;  // wide enough that the window chamfer leaves it joined to the face
module screen_rim() {
    translate([win_c[0], win_c[1], rim_z]) linear_extrude(con_face_in - rim_z + eps)
        rrect(-win[0] / 2 - rim_w, -win[1] / 2 - rim_w, win[0] / 2 + rim_w, win[1] / 2 + rim_w, 3);
}
module screen_window() {
    land = 0.8;
    d = con_face - rim_z - land;    // depth of the 45 degree chamfer
    translate([win_c[0], win_c[1], 0]) {
        translate([0, 0, rim_z - 1]) linear_extrude(land + 1 + eps) rrect(-win[0] / 2, -win[1] / 2, win[0] / 2, win[1] / 2, 1.5);
        hull() {
            translate([0, 0, rim_z + land]) linear_extrude(eps) rrect(-win[0] / 2, -win[1] / 2, win[0] / 2, win[1] / 2, 1.5);
            translate([0, 0, con_face + 0.5]) linear_extrude(eps)
                rrect(-win[0] / 2 - d - 0.5, -win[1] / 2 - d - 0.5, win[0] / 2 + d + 0.5, win[1] / 2 + d + 0.5, 1.5 + d);
        }
    }
}

knob_d    = 20;
well_d    = knob_d + 2;
well_z0   = 12;
module knob_well_body() translate([enc_c[0], enc_c[1], well_z0]) cylinder(d = well_d + 3.2, h = con_face_in - well_z0 + eps);
module knob_well_cut() {
    translate([enc_c[0], enc_c[1], well_z0 - 1]) cylinder(d = well_d, h = 40);
    translate([enc_c[0], enc_c[1], con_face - 0.8]) cylinder(d1 = well_d, d2 = well_d + 2, h = 0.8 + eps);
}

// bosses for the hat's two far holes; clear of the screen PCB's corner
module far_hat_bosses() difference() {
    for (p = hat_holes) if (p[1] > 0) translate([p[0], p[1], 0]) cylinder(d = 6.5, h = con_face_in + eps);
    translate([scr_pcb[0] - 0.6, scr_pcb[1] - 0.6, 10]) cube([scr_pcb[2] - scr_pcb[0] + 1.2, scr_pcb[3] - scr_pcb[1] + 1.2, rim_z - 10]);
}
module far_hat_boss_holes() for (p = hat_holes) if (p[1] > 0) translate([p[0], p[1], -1]) screw_pilot(10);

// outer shape in hat coordinates: open below, 3 mm chamfer on the top far edge
module con_outer_h() hull() {
    translate([-out_x, -150, -120]) cube([2 * out_x, 150 + con_far + wall, 120 + con_face - 3]);
    translate([-out_x, -150, -120]) cube([2 * out_x, 150 + con_far + wall - 3, 120 + con_face]);
}
module con_inner_h() translate([-in_x, -150, -120]) cube([2 * in_x, 150 + con_far, 120 + con_face_in]);
module con_space() intersection() {       // the console's outside: above the bay top, inside the body plan
    to_con() con_outer_h();
    plan(-out_x, y_bo, out_x, y_fo, r_out, z_top, 80);
}
module console() {
    difference() {
        union() {
            difference() {
                con_space();
                intersection() {
                    to_con() con_inner_h();
                    plan(-in_x, y_bi, in_x, y_fi, r_out - wall, z_top - 1, 80);
                }
            }
            // these hang down into the shell through the opening
            intersection() {
                to_con() { screen_rim(); knob_well_body(); far_hat_bosses(); }
                to_con() con_outer_h();
            }
            intersection() { con_screw_axis(6, -40, 3); con_space(); }
        }
        to_con() { screen_window(); knob_well_cut(); far_hat_boss_holes(); }
        intersection() { con_screw_axis(2.6, -40, 1.5); box([-out_x, -100, z_top - 1], [out_x, 200, 100]); }
    }
}

// ==================================================================== FLOOR
module floor_vents() for (x = [8:6:62]) translate([x - 1.25, -46, z_bot - 1]) linear_extrude(floor_t + 2) rrect(0, 0, 2.5, 24, 1.2);
module tie_anchor(x, y) translate([x, y, z_floor]) difference() {
    translate([-4, -3, 0]) cube([8, 6, 5]);
    translate([-5, -1.5, 1.2]) cube([10, 3, 2]);
}
// camera cradle: two uprights with grooves that the board's side edges slide down into
module camera_cradle() {
    bx = [cam_c[0] - cam_board / 2, cam_c[0] + cam_board / 2];
    zb = cam_c[1] - cam_board / 2;
    for (s = [0, 1]) {
        x0 = s == 0 ? bx[0] - 2.5 : bx[1] - 1.5;
        difference() {
            box([x0, cam_by - cam_bt - 2.2, z_floor - eps], [x0 + 4, cam_by + 2.2, z_top_in - 0.4]);
            box([s == 0 ? bx[0] - 0.3 : bx[1] - 1.5 - eps, cam_by - cam_bt - 0.2, zb],
                [s == 0 ? bx[0] + 1.5 + eps : bx[1] + 0.3, cam_by + 0.2, z_top]);
        }
    }
}
module countersunk_m3(p) translate([p[0], p[1], z_bot - 1]) {
    cylinder(d = 3.4, h = 10);
    cylinder(d1 = 7.5, d2 = 3.4, h = 1 + 2.05);
}
module floor_plate() {
    difference() {
        union() {
            plan(-in_x + fit, y_bi + fit, in_x - fit, y_fi - fit, r_out - wall - fit, z_bot, floor_t);
            // ring the thumbwheel sits on
            translate([wheel_c[0], wheel_c[1], z_floor - eps]) cylinder(d = 16, h = 0.3 + eps);
            tie_anchor(-40, 20); tie_anchor(-40, -20); tie_anchor(50, 50);
            camera_cradle();
        }
        translate([wheel_c[0], wheel_c[1], z_bot - 1]) cylinder(d = 7, h = 10);
        for (p = floor_screws) countersunk_m3(p);
        for (p = sc_holes) countersunk_m3(scp(p));      // scanner, M3 x 8 countersunk
        floor_vents();
    }
}

// ==================================================================== BASE
rim = 14;
tilt_max = 35;                       // the bolt foot travel below is sized for this
// The bolt's hex head is trapped in a channel in the base. The bolt stays square
// to the body, so as the body tilts the head slides back along the channel and
// rocks. Its flats ride the channel walls, so the bolt can't turn and the wheel
// drives the nut.
// The channel is tall enough for a 4 mm bolt head or a 5 mm nut locked on a piece
// of threaded rod to rock to tilt_max.
ch_z      = [z_base + 1.5, z_base + 12];                      // channel, 3 mm roof under the body
foot_h    = hinge_z - (ch_z[0] + 2.5);                        // head centre below the hinge plane
foot_y0   = wheel_c[1];                                       // foot when flat
foot_y1   = hinge_y - ((hinge_y - wheel_c[1]) + foot_h * sin(tilt_max)) / cos(tilt_max);  // at tilt_max
module tslot_cut() {
    x = wheel_c[0]; y0 = foot_y1 - 6.5; y1 = foot_y0 + 6.5;
    box([x - 5.2, y0, ch_z[0]], [x + 5.2, y1, ch_z[1]]);              // channel for the head
    box([x - 3.4, y0 + 1, ch_z[1] - eps], [x + 3.4, y1 - 1, z_bot + 1]); // slot for the shank
    // drop-in hole for the head, behind the travel so the head can't come out
    translate([x, y0 - 5.6, ch_z[0]]) cylinder(d = 12.8, h = base_t);
    box([x - 5.2, y0 - 5.6, ch_z[0]], [x + 5.2, y0 + eps, ch_z[1]]);
}
// suction cups (M4 stud, 30-40 mm) or screw-in rubber feet; the front pair sits
// further in, clear of the tilt bolt channel
cup_in  = 20;
cup_pos = [[-(out_x - cup_in), y_bo + cup_in], [out_x - cup_in, y_bo + cup_in],
           [-40, y_fo - cup_in], [40, y_fo - cup_in]];
cup_plate = 3;                       // plastic under the nut: suits studs 6 mm and longer
module base_lug_2d() {
    hull() {
        translate([y_fo - 2, z_base]) square([2, base_t]);
        translate([hinge_y, hinge_z]) circle(r = lug_r);
        translate([hinge_y - lug_r, z_base]) square([2 * lug_r, eps]);
    }
}
module base() {
    difference() {
        union() {
            difference() {
                translate([0, 0, z_base]) linear_extrude(base_t) rrect(-out_x, y_bo, out_x, y_fo, r_out);
                translate([0, 0, z_base - 1]) linear_extrude(base_t + 2) rrect(-out_x + rim, y_bo + rim, out_x - rim, y_fo - rim, 4);
            }
            // corner pads for the cups, cross bars
            translate([0, 0, z_base]) linear_extrude(base_t) intersection() {
                rrect(-out_x, y_bo, out_x, y_fo, r_out);
                for (p = cup_pos) translate(p) rrect(-cup_in - 1, -cup_in - 1, cup_in + 1, cup_in + 1, 4);
            }
            translate([-out_x + 1, 18, z_base]) cube([2 * out_x - 2, 12, base_t]);
            translate([-6, y_bo + 1, z_base]) cube([12, y_fo - y_bo - 2, base_t]);
            // block around the bolt channel
            translate([0, 0, z_base]) linear_extrude(base_t)
                rrect(-out_x + 1, foot_y1 - 20, wheel_c[0] + 12, y_fo - rim + 2, 3);
            for (s = [-1, 1]) translate([s > 0 ? hinge_x + lug_t + 0.3 : -hinge_x - 2 * lug_t - 0.3, 0, 0])
                rotate([90, 0, 90]) linear_extrude(lug_t) base_lug_2d();
        }
        tslot_cut();
        // hinge: M3 screw through the base lug into the body lug
        for (s = [-1, 1]) translate([s * (hinge_x + 1.5 * lug_t + 0.3), hinge_y, hinge_z]) teardrop_x(3.3, lug_t + 2, 1);
        // room for the body lugs to turn
        for (s = [-1, 1]) translate([s * (hinge_x + lug_t / 2), hinge_y, hinge_z]) rotate([0, 90, 0])
            cylinder(r = 7, h = lug_t + 0.8, center = true);
        // M4 stud through a 3 mm plate; round pocket above for a hex or knurled thumb nut
        for (p = cup_pos) translate([p[0], p[1], z_base - 1]) {
            cylinder(d = 4.5, h = base_t + 2);
            translate([0, 0, 1 + cup_plate]) cylinder(d = 16, h = base_t);
        }
    }
}

// ==================================================================== SMALL PARTS
// EC11 knob (hat coordinates): sits in the well, bottom 14 mm above the hat, top 6 mm proud of the face
knob_z0 = 14; knob_h = con_face + 6 - knob_z0;   // 15.5
enc_tip = 20;                                    // shaft tip above the hat (EC11, 20 mm shaft)
module knob(shaft = "D") {
    bore_h = enc_tip + 0.3 - knob_z0;
    difference() {
        union() {
            cylinder(d = knob_d, h = knob_h - 1);
            translate([0, 0, knob_h - 1]) cylinder(d1 = knob_d, d2 = knob_d - 2, h = 1);
        }
        // grip flutes on the part above the face
        for (a = [0:360 / 24:359]) rotate(a) translate([knob_d / 2 + 0.6, 0, con_face - knob_z0 - 1]) cylinder(d = 2.2, h = 20, $fn = 16);
        // nut / bushing clearance
        translate([0, 0, -eps]) cylinder(d = 12, h = 1.5);
        // shaft
        translate([0, 0, -eps]) intersection() {
            cylinder(d = shaft == "D" ? 6.15 : 5.95, h = bore_h);
            if (shaft == "D") translate([-5, -3.1, 0]) cube([10, 3.1 + 1.55, bore_h]);   // flat at 4.65 from the far side
        }
        // pointer dimple
        translate([0, knob_d / 2 - 3.5, knob_h - 0.6]) cylinder(d = 2, h = 1);
    }
}

// thumbwheel with an M6 nut pressed in
module tilt_wheel() {
    difference() {
        cylinder(d = wheel_d, h = wheel_t);
        for (a = [0:360 / 30:359]) rotate(a) translate([wheel_d / 2 + 0.4, 0, -1]) cylinder(d = 2.4, h = wheel_t + 2, $fn = 12);
        translate([0, 0, -1]) cylinder(d = 6.6, h = wheel_t + 2);
        translate([0, 0, wheel_t - 5.4]) cylinder(d = 10.4 / cos(30), h = 6, $fn = 6);
        for (z = [-eps, wheel_t - 0.6]) translate([0, 0, z]) difference() {
            cylinder(d = wheel_d + 1, h = 0.6 + 2 * eps);
            cylinder(d1 = z < 0 ? wheel_d - 1.2 : wheel_d, d2 = z < 0 ? wheel_d : wheel_d - 1.2, h = 0.6 + 2 * eps);
        }
    }
}

// ==================================================================== PREVIEW MOCKS
module mock_hat() {     // hat coordinates
    color("darkgreen") translate([-75.25, -38.5, -1.6]) cube([150.5, 77, 1.6]);
    color("red") translate([scr_pcb[0], scr_pcb[1], 11]) cube([scr_pcb[2] - scr_pcb[0], scr_pcb[3] - scr_pcb[1], 1.6]);
    color("black") translate([-59.85, win_c[1] - 30.24, 12.6]) cube([93.87, 60.48, glass_top - 12.6]);
    color("dodgerblue") translate([win_c[0] - 41.76, win_c[1] - 27.84, glass_top]) cube([83.52, 55.68, 0.05]);
    color("royalblue") translate([a7z[0], a7z[1], -14.2]) cube([65, 30, 1.6]);
    color("dimgray") translate([a7z[0] + 3, a7z[1], -12.6]) cube([51, 5, 12.6]);     // 2x20 header and socket
    color("silver") translate([enc_c[0], enc_c[1], 0]) { translate([-6, -6.7, 0]) cube([12, 13.4, 6.5]); cylinder(d = 7, h = 12); cylinder(d = 6, h = enc_tip); }
    color("dimgray") for (x = [-64.45, -54.65]) translate([x, -36.3, 2.5]) cube([7.6, 4.5, 15]);
    color("silver") translate([75.25 - 7.5, usbc_c[0] - 4.5, 0]) cube([7.5, 9, 3.2]);   // J2
}
module mock_acrylic() color("lightcyan", 0.35) translate([acr_x0, acr_y[0] + 0.15, z_floor]) cube([acr[0], acr[2], acr[1]]);
module mock_camera() color("teal") translate([cam_c[0], cam_by, cam_c[1]]) {
    translate([-cam_board / 2, -cam_bt, -cam_board / 2]) cube([cam_board, cam_bt, cam_board]);
    rotate([-90, 0, 0]) { translate([-7, -7, 0]) cube([14, 14, 9]); cylinder(d = 14, h = 19); }   // M12 holder and lens
    translate([-10, -cam_bt - 3, -cam_board / 2]) cube([20, 3, 5]);                         // FPC connector
}

module body_assembly(cut = false) {
    if (cut) difference() { shell(); translate([-100, -100, 18.5]) cube([200, 250, 20]); }
    else { shell(); color("dimgray") console(); }
    color("gainsboro") floor_plate();
    to_con() mock_hat();
    scanner_place() sc_assembly();
    mock_acrylic(); mock_camera();
    color("orange") translate([wheel_c[0], wheel_c[1], wheel_z[0]]) tilt_wheel();
    if (!cut) color("orange") to_con() translate([enc_c[0], enc_c[1], knob_z0]) knob("D");
}
module assembly(cut = false) {
    color("slategray") base();
    // body rotates about the hinge axis: back up, front down
    translate([0, hinge_y, hinge_z]) rotate([-tilt, 0, 0]) translate([0, -hinge_y, -hinge_z]) body_assembly(cut);
    // bolt (stays in the base slot, tilts with the body)
    color("silver") translate([0, hinge_y, hinge_z]) rotate([-tilt, 0, 0]) translate([0, -hinge_y, -hinge_z])
        let(s = (ch_z[0] - hinge_z - (hinge_y - wheel_c[1]) * sin(tilt)) / cos(tilt))
            translate([wheel_c[0], wheel_c[1], hinge_z + s]) { cylinder(d = 6, h = 45); cylinder(d = 11, h = 4, $fn = 6); }
}

// ==================================================================== PRINT ORIENTATION
module print_shell() translate([0, 0, z_top]) mirror([0, 0, 1]) shell();      // top face on the bed
module print_console() translate([0, 0, con_face]) mirror([0, 0, 1]) from_con() console();   // face on the bed
module print_floor() translate([0, 0, -z_bot]) floor_plate();
module print_base() translate([0, 0, -z_base]) base();
module print_knob(s) translate([0, 0, knob_h]) mirror([0, 0, 1]) knob(s);       // top face on the bed
// scanner parts, mirrored as they sit in the case
module print_scanner_frame() mirror([1, 0, 0]) sc_frame();
module print_rotor_a() translate([0, 0, 5.5 + sc_gt - eps]) rotate([90, 0, 0]) mirror([1, 0, 0]) sc_rotor_a();   // gear down, axle vertical
module print_rotor_b() translate([0, 0, 30.2]) rotate([0, -90, 0]) mirror([1, 0, 0]) sc_rotor_b(); // stands on its gear end

if (part == "shell") print_shell();
else if (part == "console") print_console();
else if (part == "floor") print_floor();
else if (part == "base") print_base();
else if (part == "knob_d") print_knob("D");
else if (part == "knob_knurled") print_knob("K");
else if (part == "tilt_wheel") tilt_wheel();
else if (part == "scanner_frame") print_scanner_frame();
else if (part == "rotor_a") print_rotor_a();
else if (part == "rotor_b") print_rotor_b();
else if (part == "servo_gear") sc_servo_gear();
else if (part == "scanner") sc_assembly();
else if (part == "body") body_assembly();
else if (part == "assembly") assembly();
else if (part == "cutaway") assembly(cut = true);
else if (part == "section") intersection() { body_assembly(); translate([20, -200, -100]) cube([300, 400, 300]); }   // cut at X = 20
else if (part == "parts") {
    // every printed part, laid out in its print orientation
    color("steelblue") translate([-85, 0, 0]) print_shell();
    color("dimgray") translate([85, 20, 0]) print_console();
    color("gainsboro") translate([255, 0, 0]) print_floor();
    color("slategray") translate([425, 0, 0]) print_base();
    color("orange") {
        translate([-150, -125, 0]) print_knob("D");
        translate([-120, -125, 0]) print_knob("K");
        translate([-80, -125, 0]) tilt_wheel();
        translate([-10, -135, 0]) print_scanner_frame();
        translate([70, -125, 0]) print_rotor_a();
        translate([100, -125, 0]) print_rotor_b();
        for (i = [0, 1]) translate([130 + i * 18, -125, 0]) sc_servo_gear();
    }
}
