function show_topological_matrix(T)
%Показать топологические матрицы
%T - массив топологических матриц (массив ячеек)
% © А.Ю.Дорогов
n=length(T);
for k=1:n
     subplot(1,n,k),spy(T{k});
end