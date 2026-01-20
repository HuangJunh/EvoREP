import matplotlib.pyplot as plt
import time

class Plot_:
    def __init__(self, args):
        self.start_time = time.time()
        self.args = args

    def show(self,objectives,gbest_pool,i,descriptions):

        fig = plt.figure(str(descriptions)+'_iteration'+'_'+str(i + 1))
        ax3 = fig.add_subplot(111)#133

        ax3.set_xlim((0,10))
        ax3.set_xlabel('Number of active proxies')

        ax3.set_ylim((-1, 1))

        ax3.set_ylabel('KTau')
        ax3.scatter(objectives[:,0],objectives[:,1],s=80, c='blue', marker=".", label='population')
        ax3.scatter(gbest_pool[:,0],gbest_pool[:,1],s=100, c='red', marker=".",alpha = 1.0, label='gbest_pool')
        plt.legend(loc=3)
        # plt.show()
        plt.savefig('./'+self.args.save_dir+'/imgs/'+str(descriptions)+'_'+str(i+1)+'.png')
        plt.close()
