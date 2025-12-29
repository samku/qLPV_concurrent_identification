clc
clear all

filename = 'vertices.pkl';
fid = py.open(filename, 'rb');
py_pickle = py.importlib.import_module('pickle');
data_py = py_pickle.load(fid);
fid.close();
data_struct = struct(data_py);

shape_V = double(data_struct.V.shape);
rows_V = shape_V(1);
cols_V = shape_V(2);
V_list = data_struct.V.flatten().tolist();
VV = reshape(double(V_list), [cols_V, rows_V])';
RCI = Polyhedron(VV);

shape_z = double(data_struct.z.shape);
rows_z = shape_z(1);
cols_z = shape_z(2);
z_list = data_struct.z.flatten().tolist();
zz = reshape(double(z_list), [cols_z, rows_z])';

polyopts.edgecolor = 'k';
polyopts.alpha = 0.05;
polyopts.color = 'r';
plot(polytope(RCI), polyopts);
hold on;
plot3(zz(:,1), zz(:,2), zz(:,3), 'color', 'b', 'linewidth', 1.);
scatter3(0, 0, 0, 'k', 'filled');

% --- Set Axis Ticks to LaTeX & FontSize 18 ---
ax = gca; % Get current axes handle
ax.TickLabelInterpreter = 'latex'; % Set ticks to use LaTeX
ax.FontSize = 18;                  % Set tick font size to 18

% Don't forget the labels too (as requested previously)
xlabel('$z_1$', 'Interpreter', 'latex', 'FontSize', 18);
ylabel('$z_2$', 'Interpreter', 'latex', 'FontSize', 18);
zlabel('$z_3$', 'Interpreter', 'latex', 'FontSize', 18);
xlim([-4.5,4.5]);
ylim([-4.5, 4.5]);
zlim([-4,4]);
box on;
grid on;