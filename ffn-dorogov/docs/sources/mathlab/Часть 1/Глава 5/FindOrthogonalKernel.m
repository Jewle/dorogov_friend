function W=FindOrthogonalKernel(x,y)
%ѕостроить ортогональное €дро второго пор€дка по векторам входа и выхода
% x,y Ц входной и выходной вектор.
% W Ц ортогональное €дро
              x=x/norm(x);
              y=y/norm(y);
              COSa=y(1)*x(1)-y(2)*x(2);
              SINa=y(1)*x(2)+y(2)*x(1);
              W(1,1)=COSa; W(1,2)=SINa;
              W(2,1)=SINa; W(2,2)=-COSa;
