// Gatoino smart cat laser: flat tilting case
// ---------------------------------------------------------------------------
// One OpenSCAD file for every printed part. Pick a part on the command line:
//   openscad -D 'part="shell"' -o shell.stl gatoino_case.scad
// Parts: shell, console, floor, base, knob_d, knob_knurled, tilt_wheel,
//        scanner_frame, rotor_a, rotor_b, capstan (print two),
//        tension_pin (print two), cable_grip (TPU)
// Previews only: assembly, cutaway, section, parts, scanner
//
// The toy lies flat on a base that can take suction cups in its corners. The
// body (shell + console + floor) hinges on the base along its front edge on one
// 8 mm steel rod that runs through both hinges, on four 688ZZ bearings. A thumbwheel on the left side turns a nut on an M6 rod whose foot,
// a steel barrel nut, slides in a channel in the base lined with two M3 screws,
// so the body's back rises (0 to 35 degrees) and the laser and camera aim down
// at the floor in front of the toy.
//
// The Gatoino hat (v5: v4 plus a reset switch), with the Cubie A7Z under it and
// the 4" touchscreen on top, sits tilted 20 degrees toward you under the
// console: a separate cover that frames the screen, the knob and the reset
// button together, like the display on a Prusa MK4. The front bay holds the
// laser scanner (gatoino_scanner.scad, drawn from scratch for the original
// kit's mirrors, servos and diode) behind the kit's 84 x 42 mm acrylic window,
// and a Radxa Camera 4K. Power comes in through a 90 degree USB-C plug sunk in
// the right wall, which sits 6 mm further out than the left; the cable can
// leave right, left or under the screen. Lanes on the floor carry the servo and laser leads and the camera
// ribbon.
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
out_x     = in_x + wall;            // 78.65, the left side
out_xr    = out_x + 6;              // 84.65, the right side: the USB-C plug and its cable sit inside this wall
in_xr     = out_xr - wall;          // 82.25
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
// Cubie A7Z outline under the hat, from Radxa's v1.10 drawing and J1 on the hat:
// its 40-pin header runs along the +y edge (pin 1 at the low-x end), its
// microSD slot and power USB-C are at the +x end. Its camera socket (31-pin,
// 0.3 mm, flip latch) is on its underside at the -x end, the ribbon going in
// toward +x; its fan socket (3-pin, 0.8 mm) is on top at the same end.
a7z         = [3.3, -40.44, 68.3, -10.44];
a7z_csi     = [a7z[0], -25.39, 7.3, 11.5];   // camera socket: x of the mouth, y centre, depth, width
a7z_sd      = [a7z[2] - 13.5, a7z_csi[1], 15.5, 11, 0.9];   // microSD card in its slot (underside, +x end): inner end x, y centre, length, width, thickness
a7z_fan_y   = a7z[1] + 9.4;                  // fan socket centre, y
// The A7Z hangs under the hat on a 13.5 mm extended 2x20 female header (J1),
// so Radxa's heatsink with fan for it (6530B: 65 x 30 x 11.5) fits between
// the A7Z and the hat with 4.5 mm of air above the fan.
j1_h        = 13.5;                  // J1 body (SparkFun 16764; a standard one is 8.5)
a7z_gap     = j1_h + 2.5;            // hat underside to A7Z top: J1 plus the A7Z's own header body
a7z_top     = -1.6 - a7z_gap;        // -17.6
hs_size     = [65, 30, 11.5];        // Radxa Heatsink 6530B, fan on top
rst_c       = [61.25, -26.7];        // SW1 reset switch (hat v5): TS-1187A, 5.1 x 5.1, 1.5 tall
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
function hat2body(p) = [p[0], con_Yo + p[1] * cos(con_tilt) - p[2] * sin(con_tilt), con_Zo + p[1] * sin(con_tilt) + p[2] * cos(con_tilt)];
// body Y where a hat-frame plane y = yh meets the bay top
function con_y_at_top(yh) = let(zh = (z_top - con_Zo - yh * con_s) / con_c) con_Yo + yh * con_c - zh * con_s;
con_hat_far = con_Yo + 38.5 * con_c + 1.6 * con_s;                    // hat's far bottom edge, body Y
con_open_y  = max(con_y_at_top(con_far) - 2.5, con_hat_far + 1);     // far edge of the opening in the bay top (~22)
con_screw_x = 50;                             // two M3 x 10 from inside the bay hold the console down

// ------------------------------------------------------------------ laser scanner
// gatoino_scanner.scad, mirrored so the small mirror's servo sits on the left;
// its base plate stands on the floor, the beam leaves along +Y at Z = z_floor + sc_zB.
sc_oy     = 81;                     // scanner origin, body Y (small mirror's front support clears the window)
sc_ox     = -1.5;                   // scanner origin, body X (keeps its right post clear of the camera cradle)
module scanner_place() translate([sc_ox, sc_oy, z_floor]) mirror([1, 0, 0]) children();
function scp(p) = [sc_ox - p[0], sc_oy + p[1]];
beam_z    = z_floor + sc_zB;        // 9.5

// acrylic window: the original kit's 84 x 42 x 2 sheet
acr       = [84, 42, 2];
acr_x0    = -51;                    // shifted left to make room for the camera
acr_y     = [y_fi - 2.3, y_fi];     // slot 2.3 deep against the front wall
beam_win  = [sc_ox - 29, -8, sc_ox + 29, 20];   // opening in the front wall: x0 z0 x1 z1 (beam +/-36 deg)

// ------------------------------------------------------------------ camera: Radxa Camera 4K
// 32 x 32 mm board, M12 lens holder in the middle, its 31-pin ribbon socket on
// the lens side at the bottom edge. The board slides down into a cradle on the
// floor; no screws, so the hole pattern doesn't matter.
cam_c     = [60, 2];                // lens centre X, Z (the ribbon runs straight back from here, clear of the scanner)
cam_board = 32;
cam_bt    = 1.6;
cam_by    = 80;                     // front face of the board (Y); lens front lands near the front wall
cam_hole  = 17;                     // lens opening, flares 45 degrees outward

// ------------------------------------------------------------------ tilt
// Steel takes the loads: one 8 mm steel rod is the hinge pin, through both
// hinges, turning in four 688ZZ bearings; an M6 barrel nut is the foot, and two
// M3 screws line the roof of the channel it slides in.
hinge_y   = y_fo + 6.5;             // hinge axis, in front of the bottom front edge
hinge_z   = z_bot;
// For a 180 x 180 mm bed use a 5 mm rod and 685ZZ bearings (5 x 11 x 5): hrod_d = 5, brg_d = 11.
hrod_d    = 8;                      // 8 mm steel rod (linear shaft), 100 mm long
hrod_l    = 100;
brg_d     = 16;                     // 688ZZ bearing: 8 x 16 x 5, two back to back in each body lug
brg_w     = 5;
lug_t     = 2 * brg_w;              // body lug
lug_r     = brg_d / 2 + 3;          // body lug radius (11): 3 mm of plastic round the bearings
chk_t     = 7;                      // base cheeks on both sides of each body lug
chk_r     = 6;                      // cheek radius above the hinge plane: the body's front edge swings past at 6.5
lug_gap   = 0.6;                    // cheek to lug; a 0.5 mm boss on the cheek bears on the bearings' inner rings only
// |x| of each side's outer cheek, body lug and inner cheek; the rod ends flush with the outer cheeks
wash_dz   = hrod_d / 2 + 2.2;       // the end screws sit this far below the axis; their M3 washers lap 1.3 mm over the rod
x_oc      = [hrod_l / 2 - chk_t, hrod_l / 2];          // 43 .. 50
x_lg      = [x_oc[0] - lug_gap - lug_t, x_oc[0] - lug_gap];   // 32.4 .. 42.4
x_ic      = [x_lg[0] - lug_gap - chk_t, x_lg[0] - lug_gap];   // 24.8 .. 31.8
wheel_d   = 32;
wheel_t   = 8;
wheel_c   = [-out_x - 4 + wheel_d / 2, y_fo - 27.4];   // rim sticks out 4 mm on the left
wash_t    = 1.6;                    // M6 washers above and below the wheel
wheel_z   = [z_floor + 0.3 + wash_t, z_floor + 0.3 + wash_t + wheel_t];   // -17.6 .. -9.6
col_z     = wheel_z[1] + wash_t;    // the column above the wheel starts here (-8)
base_t    = 17;
z_base    = z_bot - base_t;          // -40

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
        translate([0, 0, z_bot]) linear_extrude(z_top - z_bot - 1.2) rrect(-out_x, y_bo, out_xr, y_fo, r_out);
        translate([0, 0, z_top - 1.2]) linear_extrude(1.2) rrect(-out_x + 1.2, y_bo + 1.2, out_xr - 1.2, y_fo - 1.2, r_out - 1.2);
    }
}
module shell_cavity() plan(-in_x, y_bi, in_xr, y_fi, r_out - wall, z_bot - 1, z_top_in - z_bot + 1);
// the console sits over this opening
module con_opening() plan(-in_x, y_bi, in_xr, con_open_y, r_out - wall, z_top_in - 1, skin + 2);

// The hat's two near holes screw into these columns, the two far holes into
// the console. Each column runs square to the hat up to the rim and leans on
// the side wall, so it prints with the shell upside down.
module hat_columns() for (p = hat_holes) if (p[1] < 0) intersection() {
    hull() to_con() {
        translate([p[0], p[1], 0]) cylinder(d = 6.5, h = 40);
        translate([p[0] > 0 ? in_xr - 0.1 : -in_x, p[1] - 3.25, 0]) cube([0.1, 6.5, 40]);
    }
    box([-in_x - 1, y_bi - 1, z_floor], [in_xr + 1, y_fi, z_top]);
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
    box([-out_x, -100, z_floor], [out_xr, 200, z_top + eps]);
}

// thumbwheel: trapped between this column (above) and a ring on the floor
// (below), with a steel washer on each face. The column is 24 mm across and
// merges into the left wall.
module wheel_column() translate([wheel_c[0], wheel_c[1], col_z]) cylinder(d = 24, h = z_top_in - col_z + eps);
module wheel_column_hole() translate([wheel_c[0], wheel_c[1], col_z - 1]) cylinder(d = 8, h = z_top_in - col_z + 0.4);
module wheel_slot() {
    // opening in the left wall for the rim, plus room around the wheel and washers inside
    translate([wheel_c[0], wheel_c[1], wheel_z[0] - 0.4]) cylinder(d = wheel_d + 2, h = wheel_t + 0.8);
    translate([wheel_c[0], wheel_c[1], z_floor]) cylinder(d = 13, h = col_z - z_floor + eps);
}

// hinge lugs on the body: a ring round two 688ZZ bearings, braced up the front
// wall at about 45 degrees so it prints upside down. Below the hinge plane the
// ring is round about the axis, so it turns inside a round pocket in the base.
module body_lug_2d() difference() {
    union() {
        hull() {
            translate([y_fo - 2, hinge_z]) square([2, -hinge_z]);     // up the wall to Z = 0
            translate([hinge_y, hinge_z]) circle(r = lug_r);
        }
        translate([hinge_y, hinge_z]) circle(r = lug_r);
    }
    translate([y_fi - 20, hinge_z]) square([20, 50]);                // nothing inside the body
}
module body_lugs() for (s = [-1, 1]) translate([s > 0 ? x_lg[0] : -x_lg[1], 0, 0]) rotate([90, 0, 90]) linear_extrude(lug_t) body_lug_2d();
// bearing seat straight through (press fit); the teardrop is cut flat so it stays inside the ring
module body_lug_holes() for (s = [-1, 1]) translate([s * (x_lg[0] + x_lg[1]) / 2, hinge_y, hinge_z]) intersection() {
    teardrop_x(brg_d + 0.15, lug_t + 2, -1);
    translate([-lug_t, -20, -(lug_r - 2.1)]) cube([2 * lug_t, 40, 40]);
}

// ---------------------------------------------------------------- USB-C power
// Use a 90 degree "up/down angle" USB-C cable. Its head plugs into J2 from the
// right side and sinks into a pocket in a solid block inside the right wall,
// which is 6 mm further out than the left one, so the head sits 2.7 mm below
// the surface; the cable leaves the head downward (USB-C is reversible, so any
// up/down cable can be turned to point down) and snaps through a slot into a
// channel inside the wall that runs square to the hat down to the bottom of
// the body. Nothing stands proud of the side. From there it goes:
//   right:         straight down past the base, in a groove in the base's side
//   under screen:  into a groove under the floor, out under the back wall
//   left:          the same groove, out under the left wall
// Nothing runs out the front, under the laser and camera: a yank on the cable
// pulls the toy back toward you, not off the shelf. The grooves hold the cable
// in, so a pull lands on the case, not on the plug.
usb_head  = [7.5, 14, 29];          // pocket: depth (X), width, height (hat z: 5 above the plug axis, 24 below)
usb_cab   = 4.6;                    // cable channel (cables 3.5 to 4.5 mm)
usb_mouth = 3.4;                    // the channel's slot: narrower than the cable, it snaps in
// TPU cable grip: a split collar clipped round the cable sits in a pocket just
// under the plug head, open to the outside through a narrower mouth. A pull on
// the cable from any exit stops at the pocket's lower end, never at the plug.
grip_d    = 8.6;                    // pocket (the grip is 8.4 across, 7.4 long)
grip_x    = 79.6;                   // pocket axis, hat x (the channel's is 78.7)
grip_z    = [-31.6, -23.6];         // hat z: 1.2 mm under the head pocket
grip_mouth = 7.6;
// body Y where the channel reaches the bottom of the body (-23)
usb_y = let(zh = (z_bot - con_Zo - usbc_c[0] * con_s) / con_c) con_Yo + usbc_c[0] * con_c - zh * con_s;
module fair2d() translate([usbc_c[0], usbc_c[1]]) hull() {
    rrect(-10.5, -27, 10.5, 8.5, 5);
    rrect(-6, -70, 6, -27, 4);
}
// in hat coordinates; 2D (u, v) of fair2d -> (y, z), extruded along +x from the plug's face
module usb_block() intersection() {
    to_con() translate([75.4, 0, 0]) rotate([90, 0, 90]) linear_extrude(20) fair2d();
    shell_outer();
}
// what the floor plate keeps clear of
module usb_block_clear() to_con() translate([75.4 - fit, 0, 0]) rotate([90, 0, 90]) linear_extrude(20) offset(delta = fit) fair2d();
module usb_cut() to_con() {
    // pocket for the plug head, open to the outside
    translate([75.4, 0, 0]) rotate([90, 0, 90]) linear_extrude(20)
        translate([usbc_c[0], usbc_c[1]]) rrect(-usb_head[1] / 2, -24, usb_head[1] / 2, 5, 2);
    // cable channel down to the bottom, with its snap-in slot to the outside
    translate([76.4, usbc_c[0] - usb_cab / 2, -80]) cube([usb_cab, usb_cab, 80 + usbc_c[1] - 20]);
    translate([76.4 + usb_cab - eps, usbc_c[0] - usb_mouth / 2, -80]) cube([20, usb_mouth, 80 + usbc_c[1] - 20]);
    // microSD slot: with the power plug out, the A7Z's card slides out along +x
    // through the plug's pocket (the pocket alone is 4.5 mm too narrow for it)
    translate([75.4 - 1, a7z_sd[1] - a7z_sd[3] / 2 - 0.6, a7z_top - 1.6 - 0.5 - a7z_sd[4] - 0.8])
        cube([20 + 1, a7z_sd[3] + 1.2, a7z_sd[4] + 1.6]);
    // pocket for the TPU cable grip and its mouth
    translate([grip_x, usbc_c[0], grip_z[0]]) cylinder(d = grip_d, h = grip_z[1] - grip_z[0]);
    translate([grip_x, usbc_c[0] - grip_mouth / 2, grip_z[0]]) cube([20, grip_mouth, grip_z[1] - grip_z[0]]);
}
// the grip, in place (hat coordinates): its slit faces the inside of the case
module grip_place() translate([grip_x, usbc_c[0], grip_z[0] + 0.1]) rotate(180) cable_grip();
// TPU 95A. Split so it opens over the cable; three ribs inside bite on cables
// from 3.5 to 4.5 mm; the pocket squeezes it shut.
module cable_grip() difference() {
    union() {
        difference() { cylinder(d = 8.4, h = 7.4); translate([0, 0, -1]) cylinder(d = 4.4, h = 10); }
        for (z = [0.9, 3.2, 5.5]) translate([0, 0, z]) rotate_extrude() polygon([[1.5, 0.5], [2.3, 0], [2.3, 1.0]]);
    }
    translate([0, -0.6, -1]) cube([10, 1.2, 10]);
}
// the groove under the floor: a 2D path, sampled along its bends
function arc(c, r, a0, a1, n = 8) = [for (i = [0:n]) c + r * [cos(a0 + (a1 - a0) * i / n), sin(a0 + (a1 - a0) * i / n)]];
usb_left_y = -47;
usb_main   = concat([[76.4 + usb_cab / 2, usb_y]], arc([78, usb_y - 8], 8, 90, 180), arc([62, usb_left_y + 8], 8, 0, -90), [[-out_x - 3, usb_left_y]]);
usb_back   = concat(arc([8, usb_left_y - 8], 8, 90, 180), [[0, y_bo - 3]]);
module band(pts, w) for (i = [0:len(pts) - 2]) hull() { translate(pts[i]) circle(d = w); translate(pts[i + 1]) circle(d = w); }
module usb_paths(w) { band(usb_main, w); band(usb_back, w); }
// groove: 4.6 square inside, with a 3.4 mouth that holds the cable
module usb_groove() {
    translate([0, 0, z_bot + 1]) linear_extrude(usb_cab - 1) usb_paths(usb_cab);
    translate([0, 0, z_bot - 1]) linear_extrude(2 + eps) usb_paths(usb_mouth);
}
module usb_ridge() translate([0, 0, z_floor - eps]) linear_extrude(usb_cab + 1.2 - floor_t + eps) intersection() {
    usb_paths(usb_cab + 2.4);
    rrect(-in_x + fit, y_bi + fit, in_xr - fit, y_fi - fit, r_out - wall - fit);
}
// notches in the walls' bottom edges where the groove passes under them
module usb_wall_notch() translate([0, 0, z_bot - 1]) linear_extrude(usb_cab + 1) usb_paths(usb_cab);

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
            usb_block();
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
        usb_cut();
        usb_wall_notch();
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

// reset button, like the MK4's: a round pad cut free in the face on three
// sides, hinged on a thinned neck toward the side wall; a post under it
// reaches down to SW1. Pressing the pad 0.4 mm closes the switch.
rst_d    = 9;                       // pad
rst_neck = [7, 5];                  // neck length (toward +x) and width
rst_slot = 0.8;
rst_gap  = 0.4;                     // post tip above the switch
module rst_tongue2d() hull() {
    circle(d = rst_d);
    translate([0, -rst_neck[1] / 2]) square([rst_d / 2 + rst_neck[0], rst_neck[1]]);
}
module reset_cut() translate([rst_c[0], rst_c[1], 0]) {
    root = rst_d / 2 + rst_neck[0];
    translate([0, 0, con_face_in - 1]) linear_extrude(skin + 2) difference() {
        offset(delta = rst_slot) rst_tongue2d();
        rst_tongue2d();
        translate([root, -10]) square(20);
    }
    // neck thinned to 1.2 mm from inside so the pad flexes there, not in the post
    translate([rst_d / 2 - 0.5, -rst_neck[1] / 2 - rst_slot, con_face_in - 1]) cube([root - rst_d / 2 + 0.5, rst_neck[1] + 2 * rst_slot, 1 + skin - 1.2]);
    // a shallow ring on the pad marks it
    translate([0, 0, con_face - 0.4]) linear_extrude(1) difference() { circle(d = rst_d - 2); circle(d = rst_d - 3); }
}
module reset_post() translate([rst_c[0], rst_c[1], 1.5 + rst_gap]) {
    cylinder(d = 3.2, h = con_face_in - 1.5 - rst_gap + eps);
    translate([0, 0, con_face_in - 1.5 - rst_gap - 1.5]) cylinder(d1 = 3.2, d2 = 6.2, h = 1.5 + eps);
}

// bosses for the hat's two far holes; clear of the screen PCB's corner
module far_hat_bosses() difference() {
    for (p = hat_holes) if (p[1] > 0) translate([p[0], p[1], 0]) cylinder(d = 6.5, h = con_face_in + eps);
    translate([scr_pcb[0] - 0.6, scr_pcb[1] - 0.6, 10]) cube([scr_pcb[2] - scr_pcb[0] + 1.2, scr_pcb[3] - scr_pcb[1] + 1.2, rim_z - 10]);
}
module far_hat_boss_holes() for (p = hat_holes) if (p[1] > 0) translate([p[0], p[1], -1]) screw_pilot(10);

// outer shape in hat coordinates: open below, 3 mm chamfer on the top far edge
module con_outer_h() hull() {
    translate([-out_x, -150, -120]) cube([out_x + out_xr, 150 + con_far + wall, 120 + con_face - 3]);
    translate([-out_x, -150, -120]) cube([out_x + out_xr, 150 + con_far + wall - 3, 120 + con_face]);
}
module con_inner_h() translate([-in_x, -150, -120]) cube([in_x + in_xr, 150 + con_far, 120 + con_face_in]);
module con_space() intersection() {       // the console's outside: above the bay top, inside the body plan
    to_con() con_outer_h();
    plan(-out_x, y_bo, out_xr, y_fo, r_out, z_top, 80);
}
module console() {
    difference() {
        union() {
            difference() {
                con_space();
                intersection() {
                    to_con() con_inner_h();
                    plan(-in_x, y_bi, in_xr, y_fi, r_out - wall, z_top - 1, 80);
                }
            }
            // these hang down into the shell through the opening
            intersection() {
                to_con() { screen_rim(); knob_well_body(); far_hat_bosses(); reset_post(); }
                to_con() con_outer_h();
            }
            intersection() { con_screw_axis(6, -40, 3); con_space(); }
        }
        to_con() { screen_window(); knob_well_cut(); far_hat_boss_holes(); reset_cut(); }
        intersection() { con_screw_axis(2.6, -40, 1.5); box([-out_x, -100, z_top - 1], [out_xr, 200, 100]); }
    }
}

// ==================================================================== FLOOR
// two rests just outside the A7Z's header edge, reaching 0.8 mm under it and
// stopping 0.8 mm below the board (clear of the header's solder tails): a fall
// can't pull the A7Z off J1. Kept clear of the camera ribbon.
a7z_rest_x = [25, 50];
module a7z_rests() for (x = a7z_rest_x) let(p = hat2body([x, a7z[3] + 1, a7z_top - 1.6])) intersection() {
    translate([x - 2, p[1] - 1.5, z_floor - eps]) cube([4, 3, 30]);
    to_con() translate([-200, -200, a7z_top - 1.6 - 0.8 - 100]) cube([400, 400, 100]);
}
module floor_vents() for (x = [26:6:56]) translate([x - 1.25, -40, z_bot - 1]) linear_extrude(floor_t + 2) rrect(0, 0, 2.5, 18, 1.2);
// Camera hatch. The A7Z's camera socket is on its underside, so the ribbon is
// plugged in through this opening once the floor plate is on. The cover sits
// flush in a 2 mm seat cut into the floor's underside and takes two M3 x 8
// countersunk screws into bosses on the floor's top.
hatch      = [-24, -41.5, 13, -24];          // opening: x0, y0, x1, y1 (clear of the USB groove at y -44.7)
hatch_lip  = 2;                              // the seat is this much bigger than the opening
hatch_seat = 2;                              // seat depth, from the underside; leaves a 1.5 mm ledge
hatch_scr  = [[-28.5, -33.5], [17.5, -33.5]];
hatch_fit  = 0.2;
module hatch_seat2d(f = 0) offset(delta = -f) hull() {
    rrect(hatch[0] - hatch_lip, hatch[1] - hatch_lip, hatch[2] + hatch_lip, hatch[3] + hatch_lip, 2);
    for (p = hatch_scr) translate(p) circle(d = 9);
}
module hatch_hole2d(f = 0) rrect(hatch[0] + f, hatch[1] + f, hatch[2] - f, hatch[3] - f, 1.5);
module hatch_bosses() for (p = hatch_scr) translate([p[0], p[1], z_floor - eps]) cylinder(d = 6.5, h = 5 + eps);
module hatch_cut() {
    translate([0, 0, z_bot - 1]) linear_extrude(1 + hatch_seat) hatch_seat2d();
    translate([0, 0, z_bot - 1]) linear_extrude(floor_t + 2) hatch_hole2d();
    for (p = hatch_scr) translate([p[0], p[1], z_bot - 1]) screw_pilot(floor_t + 5 + 2);
}
module hatch_cover() difference() {
    union() {
        translate([0, 0, z_bot]) linear_extrude(hatch_seat) hatch_seat2d(hatch_fit);
        translate([0, 0, z_bot]) linear_extrude(floor_t) hatch_hole2d(hatch_fit);
    }
    for (p = hatch_scr) countersunk_m3(p);
}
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
// ---------------------------------------------------------------- cable lanes
// Servo and laser leads: a lane with a 3 mm slot along its top runs behind the
// scanner, then back along the left wall to a riser in the back-left corner,
// which takes the leads up behind the hat's near edge to its servo and laser
// headers. Push the leads in through the slot anywhere along it; a servo plug
// (7.6 x 2.6) also fits through the lane end to end.
// Camera ribbon: a flat lane with low walls and bridges along the right side,
// from behind the camera to under the A7Z; slide the ribbon under the bridges.
lane_w   = 9;                       // inside width
lane_h   = 9;                       // height above the floor
lane_t   = 1.6;                     // walls
lane_slot = 3;
lane_path = concat([[47, 30]], arc([-60, 22], 8, 90, 180), [[-68, -50]]);
riser    = [-68, y_bi + fit, 0];    // riser: x centre, back face, top (Z)
// stepped 45 degree lips, so the lane prints without support
module lane(pts, w, h) {
    difference() {
        linear_extrude(h) band(pts, w + 2 * lane_t);
        translate([0, 0, -1]) linear_extrude(h - 2.4 + 1) band(pts, w);
        for (k = [0:2]) translate([0, 0, h - 2.4 + 0.8 * k - eps]) linear_extrude(0.8 + 2 * eps)
            band(pts, max(lane_slot, w - 1.6 * (k + 1)));
        translate([0, 0, h - 0.5]) linear_extrude(1) band(pts, lane_slot);
    }
}
riser_y1 = -53;                     // front face of the riser
module riser_solid() intersection() {
    box([riser[0] - lane_w / 2 - lane_t, riser[1], z_floor - eps], [riser[0] + lane_w / 2 + lane_t, riser_y1, riser[2]]);
    plan(-in_x + fit, y_bi + fit, in_xr - fit, y_fi - fit, r_out - wall - fit, z_floor - 1, 30);
}
module riser_cut() {
    x0 = riser[0] - lane_w / 2; x1 = riser[0] + lane_w / 2;
    box([x0, riser[1] + lane_t, z_floor], [x1, riser_y1 - 1.5, riser[2] + 1]);              // inside
    box([riser[0] - lane_slot / 2, riser_y1 - 2, z_floor], [riser[0] + lane_slot / 2, riser_y1 + 1, riser[2] + 1]);   // slot
    box([x0, riser_y1 - 4, z_floor], [x1, riser_y1 + 4, z_floor + lane_h - 2.4]);             // where the lane comes in
}
// Camera ribbon: 200 mm, 31-pin 0.3 mm, contacts on the SAME side at both ends
// (the camera's own 150 mm one can't reach the A7Z's socket). From the camera it
// runs straight back along x = cam_c[0], folds at rib_fold[0] to cross under the
// A7Z, and folds again at rib_fold[1] to run +x up into the A7Z's socket. Two
// folds keep its contacts facing the board at both ends. Low bridges hold it.
rib_w    = 10.4;                     // ribbon width
rib_sock = hat2body([a7z_csi[0], a7z_csi[1], a7z_top - 1.6 - 0.6]);   // mouth of the A7Z's camera socket (body)
rib_fold = [[cam_c[0], 14], [-17, rib_sock[1]]];
function rib_head(i) = let(d = i == 0 ? [0, -1] : rib_fold[1] - rib_fold[0]) atan2(d[1], d[0]);
module rib_bridge(p, a) translate([p[0], p[1], z_floor - eps]) rotate(a) {    // ribbon heading a; it slides in under the top
    for (s = [-1, 1]) translate([-2, s * (rib_w / 2 + 0.7) - 0.6, 0]) cube([4, 1.2, 2.7]);
    translate([-2, -rib_w / 2 - 1.3, 1.5]) cube([4, rib_w + 2.6, 1.2]);
}
module fpc_guides() {
    rib_bridge([cam_c[0], 21], rib_head(0));
    for (t = [0.35, 0.6]) rib_bridge(rib_fold[0] + t * (rib_fold[1] - rib_fold[0]), rib_head(1));
}
module cable_lanes() {
    difference() {
        union() { translate([0, 0, z_floor - eps]) lane(lane_path, lane_w, lane_h); riser_solid(); }
        riser_cut();
    }
    fpc_guides();
}

module countersunk_m3(p) translate([p[0], p[1], z_bot - 1]) {
    cylinder(d = 3.4, h = 10);
    cylinder(d1 = 7.5, d2 = 3.4, h = 1 + 2.05);
}
module floor_plate() {
    difference() {
        union() {
            plan(-in_x + fit, y_bi + fit, in_xr - fit, y_fi - fit, r_out - wall - fit, z_bot, floor_t);
            // ring the thumbwheel sits on
            translate([wheel_c[0], wheel_c[1], z_floor - eps]) cylinder(d = 16, h = 0.3 + eps);
            camera_cradle();
            usb_ridge();
            cable_lanes();
            a7z_rests();
            hatch_bosses();
        }
        translate([wheel_c[0], wheel_c[1], z_bot - 1]) cylinder(d = 7, h = 10);
        hatch_cut();
        for (p = floor_screws) countersunk_m3(p);
        for (p = sc_holes) countersunk_m3(scp(p));      // scanner, M3 x 8 countersunk
        floor_vents();
        usb_groove();
        usb_block_clear();
    }
}

// ==================================================================== BASE
rim = 14;
tilt_max = 35;                       // the channel below is sized for this
// The foot of the M6 tilt rod is a steel barrel nut (cross dowel, 10 mm across,
// 16 long), locked on the rod with threadlocker. It lies across a closed
// channel in the base. The rod stays square to the body, so as the body tilts
// the barrel rolls and slides back along the channel; its length across the
// channel stops the rod from turning, so the wheel drives the rod.
// Two M3 x 50 screws, put in from the base's front face, line the channel roof
// on both sides of the rod slot, so a fall pulls the barrel against steel.
barrel_l  = 16;                     // barrel nut length: 16 is the usual steel one; 13 also works if set here
ch_w      = barrel_l + 0.5;
ch_z      = [z_base + 2, z_base + 12.4];                      // -38 .. -27.6
foot_h    = hinge_z - (ch_z[0] + 5);                          // barrel centre below the hinge plane: 10.5
foot_y0   = wheel_c[1];                                       // barrel when flat
foot_y1   = hinge_y - (hinge_y - wheel_c[1]) / cos(tilt_max) - foot_h * tan(tilt_max);  // at tilt_max (59.5)
ch_y      = [foot_y1 - 6, foot_y0 + 6.2];                     // channel, Y
drop_y    = [ch_y[1], ch_y[1] + 10.8];                        // drop-in hole for the barrel, in front of the travel
rail_dx   = 4.6;                                              // rails at wheel x +/- this
rail_z    = ch_z[1] + 1.3;                                    // they stand 0.2 below the roof
rail_y    = [ch_y[0] - 5.5, y_fo - 3.5];                      // tip, head seat
module tslot_cut() {
    x = wheel_c[0];
    box([x - ch_w / 2, ch_y[0], ch_z[0]], [x + ch_w / 2, drop_y[1], ch_z[1]]);           // channel
    box([x - 3.3, ch_y[0] + 3.5, ch_z[1] - eps], [x + 3.3, drop_y[0] + eps, z_bot + 1]);   // slot for the rod
    box([x - ch_w / 2, drop_y[0], ch_z[0]], [x + ch_w / 2, drop_y[1], z_bot + 1]);       // drop-in hole
    for (s = [-1, 1]) translate([x + s * rail_dx, 0, rail_z]) rotate([-90, 0, 0]) {
        translate([0, 0, rail_y[0]]) cylinder(d = 2.6, h = ch_y[0] - rail_y[0] + 1);   // threads in here
        translate([0, 0, ch_y[0]]) cylinder(d = 3.3, h = rail_y[1] - ch_y[0] + eps);
        translate([0, 0, rail_y[1]]) cylinder(d = 6.2, h = 10);                         // head
    }
}
// suction cups (M4 stud, 30-40 mm) or screw-in rubber feet; the front pair sits
// further in, clear of the tilt channel
cup_in  = 20;
cup_pos = [[-(out_x - cup_in), y_bo + cup_in], [out_xr - cup_in, y_bo + cup_in],
           [-40, y_fo - cup_in], [40, y_fo - cup_in]];
cup_plate = 3;                       // plastic under the nut: suits studs 6 mm and longer
// hinge: on each side a body lug between two cheeks on the base. Below the base
// top the cheeks run back into the base and down to its bottom; above it there
// is only the round end, which the body's front edge swings past 0.5 mm away.
module base_cheek_2d() {
    hull() {
        translate([y_fo - 2, z_base]) square([2, base_t]);
        translate([y_fo - 2, z_base]) square([hinge_y - y_fo + 2, eps]);
        intersection() {
            translate([hinge_y, hinge_z]) circle(r = lug_r);
            translate([hinge_y - lug_r, z_base]) square([2 * lug_r, hinge_z - z_base]);
        }
    }
    translate([hinge_y, hinge_z]) circle(r = chk_r);
}
// 0.5 mm bosses on the cheeks' inner faces: they touch the bearings' inner rings only
module cheek_bosses(d = hrod_d + 2) for (s = [-1, 1], x = [x_lg[0] - lug_gap, x_lg[1] + lug_gap - 0.5])
    translate([s * x - (s < 0 ? 0.5 : 0), hinge_y, hinge_z]) rotate([0, 90, 0]) cylinder(d = d, h = 0.5);
module lug_pockets() for (s = [-1, 1]) translate([s * (x_lg[0] + x_lg[1]) / 2, hinge_y, hinge_z])
    rotate([0, 90, 0]) cylinder(r = lug_r + 0.6, h = lug_t + 2 * lug_gap, center = true);
module base() {
    difference() {
        union() {
            difference() {
                translate([0, 0, z_base]) linear_extrude(base_t) rrect(-out_x, y_bo, out_xr, y_fo, r_out);
                translate([0, 0, z_base - 1]) linear_extrude(base_t + 2) rrect(-out_x + rim, y_bo + rim, out_xr - rim, y_fo - rim, 4);
            }
            // corner pads for the cups, cross bars
            translate([0, 0, z_base]) linear_extrude(base_t) intersection() {
                rrect(-out_x, y_bo, out_xr, y_fo, r_out);
                for (p = cup_pos) translate(p) rrect(-cup_in - 1, -cup_in - 1, cup_in + 1, cup_in + 1, 4);
            }
            translate([-out_x + 1, 18, z_base]) cube([out_x + out_xr - 2, 12, base_t]);
            // solid round the USB cable's channel on the right
            box([72, usb_y - 7, z_base], [out_xr - 1, usb_y + 7, z_bot]);
            translate([-6, y_bo + 1, z_base]) cube([12, y_fo - y_bo - 2, base_t]);
            // block around the tilt channel
            translate([0, 0, z_base]) linear_extrude(base_t)
                rrect(-out_x + 1, rail_y[0] - 8, wheel_c[0] + 13, y_fo - rim + 2, 3);
            for (s = [-1, 1]) translate([s > 0 ? x_ic[0] : -x_oc[1], 0, 0])
                rotate([90, 0, 90]) linear_extrude(x_oc[1] - x_ic[0]) base_cheek_2d();
        }
        tslot_cut();
        // USB cable, right exit: the body's channel carries on down through the base, with the
        // same snap-in slot, and turns out under the edge at the bottom
        translate([76.4, usb_y - usb_cab / 2, z_base - 1]) cube([usb_cab, usb_cab, base_t + 2]);
        translate([76.4, usb_y - usb_mouth / 2, z_base - 1]) cube([out_xr - 76.4 + 1, usb_mouth, base_t + 2]);
        translate([76.4, usb_y - usb_cab / 2, z_base - 1]) cube([out_xr - 76.4 + 1, usb_cab, 6]);
        // left and under-screen exits: small notches in the top edge
        box([-2.6, y_bo - 1, z_bot - 2.5], [2.6, y_bo + 2.5, z_bot + 1]);
        box([-out_x - 1, usb_left_y - 2.6, z_bot - 2.5], [-out_x + 2.5, usb_left_y + 2.6, z_bot + 1]);
        // hinge: a round pocket for each body lug (the bosses stay), the rod's hole through
        // all four cheeks, and at each end an M3 x 8 whose washer laps over the rod's end
        difference() { lug_pockets(); cheek_bosses(); }
        intersection() {
            translate([0, hinge_y, hinge_z]) teardrop_x(hrod_d + 0.25, hrod_l + 4, 1);
            box([-hrod_l, hinge_y - 10, hinge_z - 10], [hrod_l, hinge_y + 10, hinge_z + hrod_d / 2 + 0.5]);
        }
        for (s = [-1, 1]) translate([s * (hrod_l / 2 + 1), hinge_y, hinge_z - wash_dz]) rotate([0, -s * 90, 0]) cylinder(d = 2.6, h = 9);
        // M4 stud through a 3 mm plate; round pocket above for a hex or knurled thumb nut
        for (p = cup_pos) translate([p[0], p[1], z_base - 1]) {
            cylinder(d = 4.5, h = base_t + 2);
            translate([0, 0, 1 + cup_plate]) cylinder(d = 16, h = base_t);
        }
    }
}

// ==================================================================== SMALL PARTS
// EC11 knob (hat coordinates): sits in the well, bottom 14 mm above the hat, top 12 mm proud of the face
knob_up = 12;
knob_z0 = 14; knob_h = con_face + knob_up - knob_z0;   // 21.5
// EC11 with a 20 mm shaft (sold as a "20 mm handle"): 20 mm from the top of its
// 6.5 mm body, so the tip stands 26.5 above the hat. The knob grips only the
// flat or the knurl at the tip and clears the round shaft below it.
enc_tip  = 6.5 + 20;
enc_grip = 7;                                    // length of the D flat or knurl the knob grips
module knob(shaft = "D") {
    bore_h = enc_tip + 0.3 - knob_z0;            // 12.8
    grip0  = enc_tip - enc_grip - knob_z0;       // the grip starts this far up the bore (5.5)
    difference() {
        union() {
            cylinder(d = knob_d, h = knob_h - 1);
            translate([0, 0, knob_h - 1]) cylinder(d1 = knob_d, d2 = knob_d - 2, h = 1);
        }
        // grip flutes on the part above the face
        for (a = [0:360 / 24:359]) rotate(a) translate([knob_d / 2 + 0.6, 0, con_face - knob_z0 - 1]) cylinder(d = 2.2, h = 20, $fn = 16);
        // nut / bushing clearance
        translate([0, 0, -eps]) cylinder(d = 12, h = 1.5);
        // shaft: clear below the grip, a snug fit on the flat or the knurl
        translate([0, 0, -eps]) cylinder(d = 6.4, h = grip0 + 2 * eps);
        translate([0, 0, grip0]) intersection() {
            cylinder(d = shaft == "D" ? 6.15 : 5.95, h = bore_h - grip0);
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
    color("royalblue") translate([a7z[0], a7z[1], a7z_top - 1.6]) cube([65, 30, 1.6]);
    color("dimgray") translate([a7z[0] + 7.05, a7z[3] - 5.87, a7z_top]) cube([50.8, 5.08, a7z_gap]);   // 2x20 header and J1
    color("dimgray") translate([a7z_csi[0], a7z_csi[1] - a7z_csi[3] / 2, a7z_top - 1.6 - 1.2]) cube([a7z_csi[2], a7z_csi[3], 1.2]);   // camera socket
    mock_heatsink();
    color("silver") translate([enc_c[0], enc_c[1], 0]) { translate([-6, -6.7, 0]) cube([12, 13.4, 6.5]); cylinder(d = 7, h = 12); cylinder(d = 6, h = enc_tip); }
    color("dimgray") for (x = [-65.71, -55.91]) translate([x, -36.25, 2.5]) cube([7.6, 4.5, 15]);   // extension leads on J3, J4
    color("silver") translate([75.25 - 7.5, usbc_c[0] - 4.5, 0]) cube([7.5, 9, 3.2]);   // J2
    color("black") translate([rst_c[0] - 2.55, rst_c[1] - 2.55, 0]) { cube([5.1, 5.1, 1.1]); translate([1.55, 1.55, 0]) cube([2, 2, 1.5]); }   // SW1
}
// Radxa Heatsink 6530B on the A7Z: its outline, less a slot for the header (hat coordinates)
module mock_heatsink() color("dimgray") difference() {
    translate([a7z[0], a7z[1], a7z_top]) cube(hs_size);
    translate([a7z[0] + 6, a7z[3] - 6.8, a7z_top - 1]) cube([53, 7.8, hs_size[2] + 2]);
}
// 90 degree USB-C plug in J2, cable down (hat coordinates); a typical head
module mock_usb_plug() translate([75.4, usbc_c[0], usbc_c[1]]) {
    color("silver") translate([-6.6, -4.2, -1.3]) cube([6.6 + eps, 8.4, 2.6]);
    color("dimgray") translate([0, -6, -20]) cube([6.5, 12, 24]);
    color("dimgray") translate([3.25, 0, -20]) mirror([0, 0, 1]) cylinder(d = 4, h = 60);
}
module mock_acrylic() color("lightcyan", 0.35) translate([acr_x0, acr_y[0] + 0.15, z_floor]) cube([acr[0], acr[2], acr[1]]);
module mock_camera() color("teal") translate([cam_c[0], cam_by, cam_c[1]]) {
    translate([-cam_board / 2, -cam_bt, -cam_board / 2]) cube([cam_board, cam_bt, cam_board]);
    rotate([-90, 0, 0]) { translate([-7, -7, 0]) cube([14, 14, 9]); cylinder(d = 14, h = 19); }   // M12 holder and lens
    translate([-7, 0, -cam_board / 2 + 0.5]) cube([14, 1.6, 4.5]);                          // ribbon socket, lens side
}

module body_assembly(cut = false) {
    if (cut) difference() { shell(); translate([-100, -100, 18.5]) cube([200, 250, 20]); }
    else { shell(); color("dimgray") console(); }
    color("gainsboro") { floor_plate(); hatch_cover(); }
    to_con() mock_hat();
    intersection() { to_con() mock_usb_plug(); box([-100, -100, z_bot], [100, 150, 50]); }
    color("darkorange") to_con() grip_place();
    scanner_place() sc_assembly();
    mock_acrylic(); mock_camera();
    color("orange") translate([wheel_c[0], wheel_c[1], wheel_z[0]]) tilt_wheel();
    if (!cut) color("orange") to_con() translate([enc_c[0], enc_c[1], knob_z0]) knob("D");
}
module assembly(cut = false) {
    color("slategray") base();
    // body rotates about the hinge axis: back up, front down
    translate([0, hinge_y, hinge_z]) rotate([-tilt, 0, 0]) translate([0, -hinge_y, -hinge_z]) body_assembly(cut);
    // tilt rod: square to the body; its barrel-nut foot stays on the channel floor
    hinge_mock();
    color("silver") translate([0, hinge_y, hinge_z]) rotate([-tilt, 0, 0]) translate([0, -hinge_y, -hinge_z])
        tilt_rod_mock((foot_h + (hinge_y - wheel_c[1]) * sin(tilt)) / cos(tilt));
}
// the hinge rod, its four bearings and the two end washers (they turn about their own axis, so they stay put)
module hinge_mock() translate([0, hinge_y, hinge_z]) rotate([0, 90, 0]) {
    color("silver") cylinder(d = hrod_d, h = hrod_l, center = true);
    for (s = [-1, 1], k = [0, 1]) color("goldenrod") translate([0, 0, s * (x_lg[0] + k * brg_w) - (s < 0 ? brg_w : 0)])
        difference() { cylinder(d = brg_d, h = brg_w); translate([0, 0, -1]) cylinder(d = hrod_d + 0.1, h = brg_w + 2); }
    for (s = [-1, 1]) color("silver") translate([wash_dz, 0, s * hrod_l / 2 - (s < 0 ? 0.5 : 0)]) difference() {
        cylinder(d = 7, h = 0.5); translate([0, 0, -1]) cylinder(d = 3.2, h = 2); }
}
rod_L = 56;                          // M6 threaded rod (55 to 57 mm); its end sits 1.5 mm inside the barrel
// body coordinates; h = depth of the barrel's centre below the hinge plane
module tilt_rod_mock(h) translate([wheel_c[0], wheel_c[1], hinge_z - h]) {
    translate([0, 0, -3.5]) cylinder(d = 6, h = rod_L);
    rotate([0, 90, 0]) cylinder(d = 10, h = barrel_l, center = true);
    for (z = [wheel_z[0] - wash_t, wheel_z[1]]) translate([0, 0, z - hinge_z + h]) difference() {
        cylinder(d = 12, h = wash_t); translate([0, 0, -1]) cylinder(d = 6.4, h = 4); }
}

// ==================================================================== PRINT ORIENTATION
module print_shell() translate([0, 0, z_top]) mirror([0, 0, 1]) shell();      // top face on the bed
module print_console() translate([0, 0, con_face]) mirror([0, 0, 1]) from_con() console();   // face on the bed
module print_floor() translate([0, 0, -z_bot]) floor_plate();
module print_base() translate([0, 0, -z_base]) base();
module print_knob(s) translate([0, 0, knob_h]) mirror([0, 0, 1]) knob(s);       // top face on the bed
// scanner parts, mirrored as they sit in the case
module print_scanner_frame() mirror([1, 0, 0]) sc_frame();
module print_rotor_a() translate([0, 0, 11.5 - eps]) rotate([90, 0, 0]) mirror([1, 0, 0]) sc_rotor_a();   // drum down, axle vertical
module print_rotor_b() translate([0, 0, 30.5 - eps]) rotate([0, -90, 0]) mirror([0, 1, 0]) sc_rotor_b();  // stands on its drum end
// the case uses the scanner mirrored (scanner_place), so the printed capstan is
// the mirror image too: a left-handed groove, the same part for both servos
module print_capstan() translate([0, 0, -cap_z0]) mirror([1, 0, 0]) sc_capstan();
module print_tension_pin() sc_tension_pin();
module print_cable_grip() cable_grip();
module print_hatch() translate([0, 0, -z_bot]) hatch_cover();     // outer face on the bed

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
else if (part == "capstan") print_capstan();
else if (part == "tension_pin") print_tension_pin();
else if (part == "cable_grip") print_cable_grip();
else if (part == "hatch") print_hatch();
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
        for (i = [0, 1]) translate([130 + i * 16, -125, 0]) print_capstan();
        for (i = [0, 1]) translate([180, -120 - i * 16, 0]) print_tension_pin();
    }
    color("darkorange") translate([200, -125, 0]) print_cable_grip();
    color("gainsboro") translate([255, -150, 0]) print_hatch();
}
