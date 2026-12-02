function T=BuildTopology_KernelNetwork(Layers,R)
%ѕостроить топологию дл€ €дерной нейронной сети по структурной модели
% Layers - массив структур, 
% Layers(m).fP= размерности рецепторных полей €дер сло€
% Layers(m).fG= размерности аксоновых полей €дер сло€
% R - ранговые матрицы - набор €чеек.  ажда€ €чейка содержит ранговую
% матрицу в векторной форме хранени€.
% ¬екторна€ форма получаетс€ разверткой по столбцам адресных св€зей целевых %вершин  ранговой матрицы. ѕри ранге св€зи отличном от единицы, адрес в %развертке повтор€етс€  по значению ранга
% © ј.ё.ƒорогов
L=length(Layers); %число слоев
fP1=Layers(1).fP; 
N=sum(fP1); %размерность входа сети
fGe=Layers(end).fG;
M=sum(fGe); %размерность выхода сети
U{1}=[1:N]';
V{L}=[1:M]';
for m=1:L-1
    Rm=R{m};
    [V{m},U{m+1}]=Find_Adjacent_Topology(Rm); %построение топологических множеств
end
for m=1:L %преобразование к топологическим матрицам
    fP=Layers(m).fP;  fG=Layers(m).fG;
    Um=U{m};   Vm=V{m};
    K=length(fP);
    ti=1; tj=1;
    I=[]; J=[]; Z=[];
    for z=1:K
        p=fP(z);
        g=fG(z);
        i=Um(ti:ti+p-1);
        j=Vm(tj:tj+g-1);
        [Iz,Jz]=meshgrid(i,j);
        I=vertcat(I,Iz(:));
        J=vertcat(J,Jz(:));
        Z=vertcat(Z,ones(size(Iz(:)))*z);
        ti=ti+p;
        tj=tj+g;
    end
    T{m}=sparse(I,J,Z);
end
