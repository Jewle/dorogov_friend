function Q=InPermutation(P,G,Topology)
%построить перестановку дл€ входного терминального пол€
%  Q - перестановка - одномерный массив индекс элемента вход
% значение элемента выход перестановки 
N=prod(P);
n=length(P);
m=1;
[v{1:n}]=ind2sub(G,1)
for U=1:N
    [u{1:n}]=ind2sub(P,U);
    [Zm,Um,Vm]=Get_Kernel_Receptor_Axon_Value(u,v,P,G,m,Topology);
    Q(U)=Um;
end
%--------------------------------------------------------------------
    function Q=OutPermutation(P,G,Topology)
%построить перестановку дл€ выходного терминального пол€
%  Q - перестановка - одномерный массив индекс элемента вход
% значение элемента выход перестановки 
M=prod(G);
n=length(G);
m=n;
[u{1:n}]=ind2sub(P,1)
for V=1:M
    [v{1:n}]=ind2sub(G,V);
    [Zm,Um,Vm]=Get_Kernel_Receptor_Axon_Value(u,v,P,G,m,Topology);
    Q(V)=Vm;
end 
